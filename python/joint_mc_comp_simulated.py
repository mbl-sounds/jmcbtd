# %%
import os
import io
from contextlib import redirect_stdout
import numpy as np
import h5py
import torch as th
import torchaudio as ta
import btd
import btd_batch
import gen_lr_approx as glram
import utils
import matplotlib.pyplot as plt
import repro
import pyroomacoustics as pra
import time
import pickle
import polars as pl
import hashlib

# %%

# device = th.device("cuda" if th.cuda.is_available() else "cpu")
utils.DEVICE = "cpu"
utils.DTYPE = th.float32

args, config, out_dir, data_dir, fig_dir, logger = repro.setup_repro()
continue_last = args.continue_last
dry_run = args.dry_run
seed = config.get("seed", 1234)
task_rng = np.random.default_rng(seed)

experiment_type = config.get("type", "simulated")
mc_runs = config.get("mc_runs", 1)  # number of monte carlo runs
algorithms = config.get(
    "algorithms", ["jmcbtd", "sbtd", "glram"]
)  # dict with per-alg parameters

c_ratio_range = config["parameters"]["c_ratio_range"]
c_ratio_points = config["parameters"]["c_ratio_points"]
match experiment_type:
    case "simulated":  # simulate room and RIRs
        fs = config["parameters"]["fs"]
        c = config["parameters"]["c"]
        margin = config["parameters"]["margin"]
        nx = config["parameters"]["nx"]
        ny = config["parameters"]["ny"]
        z_plane = config["parameters"]["z_plane"]
        room_dim = config["parameters"]["room_dim"]
        rt60 = config["parameters"]["rt60"]
        source_positions = np.array(config["parameters"]["source_positions"])
        nr_srcs = source_positions.shape[0]
        nr_mics = nx * ny
        x_vals = np.linspace(margin, room_dim[0] - margin, nx)
        y_vals = np.linspace(margin, room_dim[1] - margin, ny)
        xx, yy = np.meshgrid(x_vals, y_vals, indexing="ij")
        mic_positions = np.vstack([xx.ravel(), yy.ravel(), np.full(xx.size, z_plane)]).T
        logger.info(f"Simulating with dimensions {room_dim} m")
        e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
        room = pra.ShoeBox(
            room_dim,
            fs=fs,
            materials=pra.Material(e_absorption),
            max_order=max_order,
            use_rand_ism=True,
        )
        logger.info(f"Adding {nr_mics} microphones and {nr_srcs} sources")
        room.add_microphone_array(mic_positions.T)
        for src_pos in source_positions:
            room.add_source(src_pos)
        fig_room, ax = room.plot()
        fig_room.savefig(os.path.join(fig_dir, f"room_setup.pdf"), bbox_inches="tight")
        plt.close(fig_room)

        room.compute_rir()
        rts = np.max(room.measure_rt60())
        t60_samples = int(np.ceil(rts * fs))
        logger.info(
            f"Measured RT60: maximum {rts} s, mean: {np.mean(room.measure_rt60())} s"
        )

def get_true_rirs(n_h, nr_src):
    if experiment_type == "simulated":
        rirs_true = []
        for mic in range(nr_mics):
            rir = th.zeros(n_h, dtype=utils.DTYPE, device=utils.DEVICE)
            rir_len = min(len(room.rir[mic][nr_src]), n_h)
            rir[:rir_len] = th.tensor(
                room.rir[mic][nr_src][:rir_len],
                dtype=utils.DTYPE,
                device=utils.DEVICE,
            )
            rirs_true.append(rir)
    return rirs_true


def get_block_ranks_from_c_ratio_range(n_s, c_ratio_range, core_rank, c_ratio_points, alg=None):
    # ensure we only evaluate a few points in the given compression ratio range
    blocks_set = []
    if alg == "sbtd":
        end_blocks = 1000  # for sbtd, we can't go too high because of memory not sure why
    else:
        end_blocks = 5000
    for blocks in range(
        1, end_blocks, 1
    ):  # for sbtd, we can't go too high because of memory not sure why
        c_ratio_ind = btd.c_ratio_block_term_decomposition(
            n_s,
            [core_rank] * blocks,
        )
        if c_ratio_ind > c_ratio_range[1]:
            continue  # we start from big compression ratios
        if c_ratio_ind < c_ratio_range[0]:
            break
        blocks_set.append(blocks)
    if len(blocks_set) == 0:
        logger.warning(
            f"No valid compression ratios for core_rank={core_rank}, {blocks_set}, skipping."
        )
        return []
    if len(blocks_set) > c_ratio_points:
        # pick only a few points
        blocks_set = task_rng.choice(
            np.unique(
                np.linspace(
                    blocks_set[0], blocks_set[-1], c_ratio_points * mc_runs
                ).astype(int)
            ),
            c_ratio_points,
            replace=False,
        ).tolist()  # do some randomness for monte carlo runs
    return blocks_set


def check_task_done(alg, task_id):
    file_name = os.path.join(
        data_dir,
        alg,
        f"{task_id}.pkl",
    )
    return os.path.exists(file_name)


def seed_from_task(task_id: str) -> int:
    # 32-bit seed for np.random.seed
    h = hashlib.blake2b(task_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "little", signed=False)


# %%
def run_jmcbtd():
    logger.info("Running joint multichannel BTD with clustering")
    task_idx = 0
    for num_modes in D_set:
        logger.info(f"Constructing tensors for D={num_modes}:")
        n_s = utils.get_smallest_squarest(t60_samples, num_modes)
        n_h = np.prod(n_s)
        logger.info(
            f"Truncating RIRs to {n_h} = {"x".join(map(str, n_s))} samples (RT60 = {rts:.2f} s => {t60_samples} samples)"
        )
        for nr_src in range(nr_srcs):
            rirs_true = get_true_rirs(n_h, nr_src)

            for sigma in sigma_set:
                for affinity_threshold in affinity_threshold_set:
                    for core_rank_ in core_rank_set:
                        if core_rank_ > min(n_s):
                            logger.warning(
                                f"Core rank {core_rank_} too large for tensor shape {n_s}, skipping."
                            )
                            task_idx += 1
                            continue  # invalid core rank
                        core_rank = [core_rank_] * num_modes
                        for mc_run in range(mc_runs):
                            blocks_set = get_block_ranks_from_c_ratio_range(
                                n_s, c_ratio_range, core_rank, c_ratio_points, alg="jmcbtd"
                            )
                            for blocks in blocks_set:
                                c_ratio_ind = btd.c_ratio_block_term_decomposition(
                                    n_s, [core_rank] * blocks
                                )
                                task_id = (
                                    f"{config['experiment_name']}-jmcbtd-"
                                    + f"D{num_modes}-"
                                    + f"core{'x'.join(map(str, core_rank))}-"
                                    + f"sigma{sigma}-at{affinity_threshold}-"
                                    + f"R{blocks}-s{nr_src}"
                                    + f"-mc{mc_run}"
                                )
                                seed_ = seed_from_task(task_id)
                                logger.info(
                                    f"Starting run {nr_src+1}/{nr_srcs} {task_id}"
                                )
                                logger.info(f"Randomness: {seed_}")
                                # random.seed(seed_)
                                np.random.seed(seed_)
                                th.manual_seed(seed_)

                                if continue_last and check_task_done("jmcbtd", task_id):
                                    logger.info(
                                        f"Skipping already completed task {task_id}"
                                    )
                                    continue
                                if dry_run:
                                    logger.info(
                                        f"Not running {nr_src+1}/{nr_srcs} {task_id} though (dry run)."
                                    )
                                    continue

                                start_time = time.time()

                                # data to save
                                data = {
                                    "task_id": task_id,
                                    "mc_run": mc_run,
                                    "task_seed": seed_,
                                    "config": config,
                                    "rirs_true": rirs_true,
                                    "c_ratio": c_ratio_ind,
                                    "n_s": n_s,
                                    "blocks": blocks,
                                    "core_rank": core_rank,
                                    "sigma": sigma,
                                    "affinity_threshold": affinity_threshold,
                                    "n_h": n_h,
                                    "nr_src": nr_src,
                                }

                                # # Joint compression
                                blocks_to_cluster_ = [
                                    (
                                        [block for block in range(blocks - 2)]
                                        if d < num_modes
                                        else []
                                    )
                                    for d in range(num_modes)
                                ]
                                data["blocks_to_cluster"] = blocks_to_cluster_
                                output_capture = io.StringIO()
                                with redirect_stdout(
                                    output_capture
                                ):  # capture whatever functions are potentially yapping about
                                    result_ = (
                                        btd_batch.block_term_decomposition_clustering(
                                            th.stack(
                                                [rir.reshape(n_s) for rir in rirs_true],
                                                dim=0,
                                            ),
                                            blocks,
                                            core_rank,
                                            blocks_to_cluster=blocks_to_cluster_,
                                            sigma=sigma,
                                            affinity_threshold=affinity_threshold,
                                            iter_outer=iter_outer,
                                            iter_inner=iter_inner,
                                            return_errors=True,
                                            n_clusters_max=n_clusters_max,
                                        )
                                    )
                                captured_output = output_capture.getvalue()
                                logger.info(captured_output)

                                reconstructed_rirs_ind = (
                                    btd_batch.reconstruct_btd(
                                        result_["cores_ind"],
                                        *result_["factors_ind"],
                                        batch_dims=1,
                                    )
                                    .cpu()
                                    .flatten(1, -1)
                                )
                                reconstructed_rirs_cl = (
                                    btd_batch.reconstruct_btd(
                                        result_["cores"],
                                        *result_["factors"],
                                        batch_dims=1,
                                    )
                                    .cpu()
                                    .flatten(1, -1)
                                )

                                logger.info(
                                    f"Mean relative error individual:"
                                    + f"{20*np.log10(np.mean(result_["errors"]["ind"][-1]))} dB"
                                    + f"at compression ratio {c_ratio_ind}",
                                )
                                logger.info(
                                    f"Mean relative error clustered:"
                                    + f"{20*np.log10(np.mean(result_["errors"]["cl"][-1]))} dB"
                                    + f"at compression ratio {result_["c_ratio_cl"]}",
                                )
                                data.update(result_)
                                data["reconstructed_rirs_ind"] = reconstructed_rirs_ind
                                data["reconstructed_rirs_cl"] = reconstructed_rirs_cl

                                end_time = time.time()
                                elapsed_time = end_time - start_time
                                # time_per_task.append(elapsed_time)
                                # avg_time = np.mean(time_per_task)
                                # remaining_tasks = total_tasks - len(time_per_task)
                                # eta = remaining_tasks * avg_time
                                logger.info(f"Run completed in {elapsed_time:.2f} s.")
                                data["elapsed_time"] = elapsed_time
                                task_idx += 1
                                yield data


def run_sbtd():
    logger.info("Running stacked BTD")
    for num_modes in D_set:
        logger.info(f"Constructing tensors for D={num_modes}:")
        n_s = utils.get_smallest_squarest(t60_samples, num_modes)
        n_h = np.prod(n_s)
        n_s = [nr_mics] + n_s  # prepend mic dimension
        logger.info(
            f"Truncating RIRs to {n_h} = {"x".join(map(str, n_s))} samples (RT60 = {rts:.2f} s => {t60_samples} samples)"
        )
        for nr_src in range(nr_srcs):
            rirs_true = get_true_rirs(n_h, nr_src)
            for core_rank_ in core_rank_set:
                if core_rank_ > min(n_s):
                    logger.warning(
                        f"Core rank {core_rank_} too large for tensor shape {n_s}, skipping."
                    )
                    continue  # invalid core rank
                core_rank = [core_rank_] * (num_modes + 1)
                for mc_run in range(mc_runs):
                    blocks_set = get_block_ranks_from_c_ratio_range(
                        n_s, c_ratio_range, core_rank, c_ratio_points, alg="sbtd"
                    )
                    for blocks in blocks_set:
                        c_ratio = btd.c_ratio_block_term_decomposition(
                            n_s, [core_rank] * blocks
                        )
                        task_id = (
                            f"{config['experiment_name']}-sbtd-"
                            + f"-D{num_modes}-"
                            + f"core{'x'.join(map(str, core_rank))}-"
                            + f"R{blocks}-s{nr_src}"
                            + f"-mc{mc_run}"
                        )
                        seed_ = seed_from_task(task_id)
                        logger.info(f"Starting run {nr_src+1}/{nr_srcs} {task_id}")
                        logger.info(f"Randomness: {seed_}")
                        # random.seed(seed_)
                        np.random.seed(seed_)
                        th.manual_seed(seed_)
                        if continue_last and check_task_done("sbtd", task_id):
                            logger.info(f"Skipping already completed task {task_id}")
                            continue
                        if dry_run:
                            logger.info(
                                f"Not running {nr_src+1}/{nr_srcs} {task_id} though (dry run)."
                            )
                            continue

                        start_time = time.time()

                        # data to save
                        data = {
                            "task_id": task_id,
                            "mc_run": mc_run,
                            "task_seed": seed_,
                            "config": config,
                            "rirs_true": rirs_true,
                            "c_ratio": c_ratio,
                            "n_s": n_s,
                            "blocks": blocks,
                            "core_rank": core_rank,
                            "n_h": n_h,
                            "nr_src": nr_src,
                        }

                        cores, factors, errors = btd_batch.block_term_decomposition(
                            th.stack([rir.reshape(n_s[1:]) for rir in rirs_true], dim=0),
                            blocks,
                            core_rank,
                            iter_outer=iter_outer,
                            iter_inner=iter_inner,
                            return_errors=True,
                        )
                        reconstructed_rirs = (
                            btd_batch.reconstruct_btd(cores, *factors)
                            .cpu()
                            .flatten(1, -1)
                        )
                        reconstruction_error = [
                            utils.NM(reconstructed_rirs[i], rirs_true[i])
                            for i in range(nr_mics)
                        ]
                        data["reconstruction_error"] = reconstruction_error
                        logger.info(
                            f"Mean relative error:"
                            + f"{20*np.log10(np.mean(errors[-1]))} dB"
                            + f"at compression ratio {c_ratio}",
                        )
                        data.update(
                            {
                                "cores": cores,
                                "factors": factors,
                                "errors": errors,
                                "reconstructed_rirs": reconstructed_rirs,
                            }
                        )
                        end_time = time.time()
                        elapsed_time = end_time - start_time
                        # time_per_task.append(elapsed_time)
                        # avg_time = np.mean(time_per_task)
                        # remaining_tasks = total_tasks - len(time_per_task)
                        # eta = remaining_tasks * avg_time
                        logger.info(f"Run completed in {elapsed_time:.2f} s.")
                        data["elapsed_time"] = elapsed_time
                        yield data


def run_glram():
    logger.info("Running GLRAM")
    num_modes = 2  # GLRAM only works for 2D matrices
    logger.info(f"Constructing tensors for D={num_modes}:")
    n_s = utils.get_smallest_squarest(t60_samples, num_modes)
    n_h = np.prod(n_s)

    logger.info(
        f"Truncating RIRs to {n_h} = {"x".join(map(str, n_s))} samples (RT60 = {rts:.2f} s => {t60_samples} samples)"
    )
    for nr_src in range(nr_srcs):
        rirs_true = get_true_rirs(n_h, nr_src)
        for common_left in common_left_set:
            core_rank_set = []
            for mc_run in range(mc_runs):
                for core_rank_ in range(1, min(n_s) + 1):
                    core_rank = [core_rank_] * num_modes
                    c_ratio = utils.c_ratio_glram(
                        n_s,
                        core_rank[0],
                        core_rank[1],
                        nr_mics,
                        nr_mics,
                        1 if common_left else nr_mics,
                    )
                    if c_ratio < c_ratio_range[0] or c_ratio > c_ratio_range[1]:
                        continue
                    core_rank_set.append(core_rank_)
                if len(core_rank_set) == 0:
                    logger.warning(f"No valid core ranks found, skipping.")
                    continue
                if len(core_rank_set) > c_ratio_points:
                    core_rank_set.sort()
                    core_rank_set = task_rng.choice(
                        np.unique(
                            np.linspace(
                                core_rank_set[0],
                                core_rank_set[-1],
                                c_ratio_points * mc_runs,
                            ).astype(int)
                        ),
                        c_ratio_points,
                        replace=False,
                    ).tolist()
                for core_rank_ in core_rank_set:
                    core_rank = [core_rank_] * num_modes
                    c_ratio = utils.c_ratio_glram(
                        n_s,
                        core_rank[0],
                        core_rank[1],
                        nr_mics,
                        nr_mics,
                        1 if common_left else nr_mics,
                    )
                    task_id = (
                        f"{config['experiment_name']}-glram-"
                        + f"comleft{common_left}-"
                        + f"core{'x'.join(map(str, core_rank))}-"
                        + f"s{nr_src}"
                        + f"-mc{mc_run}"
                    )
                    seed_ = seed_from_task(task_id)
                    logger.info(f"Starting run {nr_src+1}/{nr_srcs} {task_id}")
                    logger.info(f"Randomness: {seed_}")
                    # random.seed(seed_)
                    np.random.seed(seed_)
                    th.manual_seed(seed_)

                    if continue_last and check_task_done("glram", task_id):
                        logger.info(f"Skipping already completed task {task_id}")
                        continue
                    if dry_run:
                        logger.info(
                            f"Not running {nr_src+1}/{nr_srcs} {task_id} though (dry run)."
                        )
                        continue
                    start_time = time.time()

                    # data to save
                    data = {
                        "task_id": task_id,
                        "mc_run": mc_run,
                        "task_seed": seed_,
                        "config": config,
                        "rirs_true": rirs_true,
                        "c_ratio": c_ratio,
                        "n_s": n_s,
                        "core_rank": core_rank,
                        "n_h": n_h,
                        "nr_src": nr_src,
                        "blocks": 1,
                        "common_left": common_left,
                    }
                    Hs = (
                        th.stack([rir.reshape(n_s) for rir in rirs_true], dim=-1)
                        .cpu()
                        .numpy()
                    )

                    reconstruction_error = []
                    rirs_reconstructed = []

                    L, D, R = glram.gen_low_rank_matrix_approx(
                        Hs,
                        core_rank[0],
                        core_rank[1],
                        L=None,
                        R=None,
                    )  # compute one left and one right factor
                    Ls = []
                    Rs = []
                    # reference_rir = th.Tensor(L @ D[:, :, 0] @ R.T).type(utils.DTYPE)
                    # Ls.append(L)
                    # Rs.append(R)
                    # reconstruction_error.append(
                    #     utils.NM(reference_rir.flatten(), rirs_true[0])
                    # )
                    for i in range(
                        0, nr_mics
                    ):  # now refine the right factor for each mic
                        L_, D_, R_ = glram.gen_low_rank_matrix_approx(
                            Hs[:, :, i, None],
                            core_rank[0],
                            core_rank[1],
                            L=None if not common_left else L,
                        )
                        Ls.append(L_)
                        D[:, :, i] = D_.squeeze()
                        Rs.append(R_)
                        rir_ = th.Tensor(
                            (L_ @ D[:, :, i] @ R_.T).flatten(), device=utils.DEVICE
                        ).type(utils.DTYPE)
                        reconstruction_error.append(utils.NM(rir_, rirs_true[i]))
                        rirs_reconstructed.append(rir_)
                    data.update(
                        {
                            "Ls": [
                                th.Tensor(L_.copy(), device=utils.DEVICE).type(
                                    utils.DTYPE
                                )
                                for L_ in Ls
                            ],
                            "D": th.Tensor(D, device=utils.DEVICE).type(utils.DTYPE),
                            "Rs": [
                                th.Tensor(R.copy(), device=utils.DEVICE).type(utils.DTYPE)
                                for R in Rs
                            ],
                            "reconstruction_error": reconstruction_error,
                            "rirs_reconstructed": rirs_reconstructed,
                        }
                    )
                    end_time = time.time()
                    elapsed_time = end_time - start_time
                    # time_per_task.append(elapsed_time)
                    # avg_time = np.mean(time_per_task)
                    # remaining_tasks = total_tasks - len(time_per_task)
                    # eta = remaining_tasks * avg_time
                    logger.info(f"Run completed in {elapsed_time:.2f} s.")
                    data["elapsed_time"] = elapsed_time
                    yield data


def do_data(
    alg,
    data,
    data_dir,
    fig_dir,
    plots=["conv", "rirs", "clusters", "room", "clusters"],
):
    rirs_true = data["rirs_true"]
    n_h = data["n_h"]
    blocks = data["blocks"]
    num_modes = len(data["n_s"])
    core_rank = data["core_rank"]
    nr_src = data["nr_src"]
    data_id = data["task_id"]
    logger.info(f"Processing data {data_id}")
    if alg == "jmcbtd":
        reconstructed_rirs_ind = data["reconstructed_rirs_ind"]
        reconstructed_rirs_cl = data["reconstructed_rirs_cl"]
    elif alg == "sbtd":
        reconstructed_rirs_ind = data["reconstructed_rirs"]
        reconstructed_rirs_cl = None
    elif alg == "glram":
        reconstructed_rirs_ind = data["rirs_reconstructed"]
        reconstructed_rirs_cl = None

    if "rirs" in plots:
        fig_ir = plt.figure(figsize=(5, 3))
        idx = 0
        timeax = np.arange(n_h) / fs
        plt.plot(timeax, rirs_true[idx].cpu().numpy(), label=f"Microphone {idx + 1}")
        plt.xlabel("Time [s]")
        plt.ylabel("Amplitude")
        plt.grid()
        fig_ir.savefig(
            os.path.join(fig_dir, f"room_impulse_response_id{idx}_{data_id}.pdf"),
            bbox_inches="tight",
        )
        plt.close(fig_ir)
    if "conv" in plots:
        fig_conv = plt.figure(figsize=(5, 4))
        ax = fig_conv.add_subplot(111)
        match alg:
            case "jmcbtd":
                err = np.array(data["errors"]["ind"])
                c_ratio = data["c_ratio"]
                ax.plot(
                    20 * np.log10(np.mean(err, axis=1)),
                    linewidth=2,
                    linestyle="--",
                    label=f"Individual BTD C={c_ratio:.2f}",
                )
                if "errors" in data and "cl" in data["errors"]:
                    err = np.array(data["errors"]["cl"])
                    c_ratio = data["c_ratio_cl"]
                    ax.plot(
                        20 * np.log10(np.mean(err, axis=1)),
                        linewidth=2,
                        linestyle="-",
                        label=f"Clustered BTD C={c_ratio:.2f}",
                    )
                ax.set_xlabel("Iteration")
                ax.set_ylabel("Reconstruction Error (dB)")
                ax.grid()
                ax.legend()
            case "sbtd":
                err = data["errors"]
                c_ratio = data["c_ratio"]
                ax.plot(
                    20 * np.log10(err),
                    linewidth=2,
                    linestyle="--",
                    label=f"Stacked BTD C={c_ratio:.2f}",
                )
                ax.set_xlabel("Iteration")
                ax.set_ylabel("Reconstruction Error (dB)")
                ax.grid()
                ax.legend()
        fig_conv.savefig(
            os.path.join(
                fig_dir,
                f"conv_{data_id}.pdf",
            ),
            bbox_inches="tight",
        )
        plt.close(fig_conv)

    # Plot true vs reconstructed RIR
    rir_fig_dir = os.path.join(fig_dir, "rirs")
    os.makedirs(rir_fig_dir, exist_ok=True)
    for idx in range(min(3, nr_mics)):
        fig_rir = utils.plot_details(
            rirs_true[idx].cpu(),
            reconstructed_rirs_ind[idx].cpu(),
        )
        fig_rir.savefig(
            os.path.join(
                rir_fig_dir,
                f"rir_comparison_ind_{idx}_{data_id}.pdf",
            )
        )
        plt.close(fig_rir)
        if reconstructed_rirs_cl is None:
            continue
        fig_rir = utils.plot_details(
            rirs_true[idx].cpu(),
            reconstructed_rirs_cl[idx].cpu(),
        )
        fig_rir.savefig(
            os.path.join(
                rir_fig_dir,
                f"rir_comparison_cl_{idx}_{data_id}.pdf",
            )
        )
        plt.close(fig_rir)

    if experiment_type == "simulated" and "room" in plots:
        match alg:
            case "jmcbtd":
                final_errors_ind = data["errors"]["ind"][-1]
                final_errors_cl = data["errors"]["cl"][-1]
            case "sbtd":
                final_errors_ind = data["reconstruction_error"]
                final_errors_cl = None
            case "glram":
                final_errors_ind = data["reconstruction_error"]
                final_errors_cl = None
        fig_room_err = utils.plot_reconstruction_error(
            final_errors_ind,
            mic_positions,
            room_dim,
            source_positions[nr_src],
            nx,
            ny,
        )
        fig_room_err.text(
            0.2, 0.8, f"C={data['c_ratio']:.2f}", transform=fig_room_err.transFigure
        )
        fig_room_err.savefig(
            os.path.join(
                fig_dir,
                f"room_error_ind_{data_id}.pdf",
            ),
            bbox_inches="tight",
        )
        plt.close(fig_room_err)

        if final_errors_cl is not None:
            fig_room_err = utils.plot_reconstruction_error(
                final_errors_cl,
                mic_positions,
                room_dim,
                source_positions[nr_src],
                nx,
                ny,
            )
            fig_room_err.text(
                0.2,
                0.8,
                f"C = {data['c_ratio_cl']:.2f}",
                transform=fig_room_err.transFigure,
            )
            fig_room_err.savefig(
                os.path.join(
                    fig_dir,
                    f"room_error_cl_{data_id}.pdf",
                ),
                bbox_inches="tight",
            )
            plt.close(fig_room_err)

    # Plot clusters
    if alg == "jmcbtd" and "clusters" in plots:
        clusters = data["clusters"]
        blocks_to_cluster_ = data["blocks_to_cluster"]
        cluster_fig_dir = os.path.join(fig_dir, "clusters")
        os.makedirs(cluster_fig_dir, exist_ok=True)
        for d in range(num_modes):
            if blocks_to_cluster_[d] == []:
                continue
            for k_to_plot in blocks_to_cluster_[d]:
                fig = utils.plot_clusters_topdown_affinity(
                    mic_positions,
                    source_positions[nr_src],
                    clusters,
                    k_to_plot,
                    room_dim,
                    "white",
                )
                fig.savefig(
                    os.path.join(
                        cluster_fig_dir,
                        f"clusters_{d}_{k_to_plot}_{data_id}.pdf",
                    ),
                    bbox_inches="tight",
                )
                plt.close(fig)

    # Save data
    file_name = os.path.join(
        data_dir,
        f"{data_id}.pkl",
    )
    with open(file_name, "wb") as f:
        pickle.dump(
            data,
            f,
        )
    # end_time = time.time()
    # elapsed_time = end_time - start_time
    # time_per_task.append(elapsed_time)
    # avg_time = np.mean(time_per_task)
    # remaining_tasks = total_tasks - len(time_per_task)
    # eta = remaining_tasks * avg_time
    # logger.info(
    #     f"Task {len(time_per_task)}/{total_tasks} completed in {elapsed_time:.2f} s. Data saved to {file_name}. Estimated time remaining: {eta:.2f} s ({eta/3600:.2f} h)."
    # )
    logger.info(f"Data saved to {file_name}.")


for alg in algorithms:
    alg_dir = os.path.join(data_dir, alg)
    os.makedirs(alg_dir, exist_ok=True)
    fig_alg_dir = os.path.join(fig_dir, alg)
    os.makedirs(fig_alg_dir, exist_ok=True)
    match alg:  # get algorithm-specific parameters
        case "jmcbtd":
            D_set = config["algorithms"][alg]["D"]
            core_rank_set = config["algorithms"][alg]["core_rank"]
            sigma_set = config["algorithms"][alg]["sigma"]
            affinity_threshold_set = config["algorithms"][alg]["affinity_threshold"]
            n_clusters_max = config["algorithms"][alg]["n_clusters_max"]
            iter_outer = config["algorithms"][alg]["iter_outer"]
            iter_inner = config["algorithms"][alg]["iter_inner"]
            for data_ in run_jmcbtd():
                do_data(
                    alg,
                    data_,
                    alg_dir,
                    fig_alg_dir,
                    plots=["conv", "rirs", "clusters", "room"],
                )
        case "sbtd":
            D_set = config["algorithms"][alg]["D"]
            core_rank_set = config["algorithms"][alg]["core_rank"]
            iter_outer = config["algorithms"][alg]["iter_outer"]
            iter_inner = config["algorithms"][alg]["iter_inner"]
            for data_ in run_sbtd():
                do_data(alg, data_, alg_dir, fig_alg_dir, plots=["conv", "rirs", "room"])
        case "glram":
            common_left_set = config["algorithms"][alg].get("common_left", [True, False])
            for data_ in run_glram():
                do_data(alg, data_, alg_dir, fig_alg_dir, plots=["rirs", "room"])
