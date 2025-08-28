import numpy as np
import pandas as pd
import os

from cmdstanpy import CmdStanModel
import random

def list_directories_in_current_directory():
    """
    Lists all directories within the current working directory.
    """
    directories = []
    for item in os.listdir('.'):  # '.' represents the current directory
        if os.path.isdir(item):
            directories.append(item)
    return directories

def gen_sum_values(ci_table, true_values):

    lower = np.asarray(ci_table.loc[.025]) # shape: (N, )
    middle = np.asarray(ci_table.loc[0.50])
    upper = np.asarray(ci_table.loc[.975]) # shape: (N, )
    within_interval, coverage_rate = check_if_covered(true_values, lower, upper)

    return lower, middle, upper, within_interval, coverage_rate


def check_if_covered(true_params, lower, upper):
    """
    true_params: shape = (N,), the true param value for each patient
    #check whether the true parameter lies within the interval is a good way to evaluate model accuracy on simulated data.
    this measures how well the model can estimate the parameter
    """
    within_interval = (lower <= true_params) & (true_params <= upper)
    coverage_rate = np.mean(within_interval)
    return within_interval, coverage_rate

def get_beta_sigma_true_values():
    beta_sigma_dictionary = {}
    true_df = pd.read_csv("true_values/pd_betas_sigmas.csv")
    variables = true_df['variable'].values
    true_df = true_df.set_index('variable')
    for var in variables:
        row = true_df.loc[var]
        beta_sigma_dictionary[var] = row.to_dict()
    return beta_sigma_dictionary

def get_quartiles(samples):
    lower = samples.quantile(0.025)
    middle = samples.quantile(0.50)
    upper = samples.quantile(0.975)
    return float(lower), float(middle), float(upper)

def save_population_results(df_fit, summary, population_true_values, output_directory, pd_only):
    # names of potential estimated population level parameters
    dict_vars_est = {
        'A': ["beta_A_0", "beta_A_age", "beta_A_sofa"],
        'c': ["beta_c_0", "beta_c_age", "beta_c_sofa"],
        'g': ["beta_gamma_0", "beta_gamma_age", "beta_gamma_sofa"]
    }
    if pd_only:
        dict_vars_est.pop("A", None)

    pop_param_results = []

    for var in dict_vars_est.keys():
        for pop_term in dict_vars_est[var]:
            assert pop_term in df_fit.columns, f"Missing posterior samples for {pop_term}"
            assert pop_term in population_true_values, f"Missing true value for {pop_term}"
            samples = df_fit[pop_term]
            lower, middle, upper = get_quartiles(samples)
            true_val = population_true_values[pop_term]
            abs_error = np.abs(true_val - middle)
            w_in_interval = lower <= true_val <= upper
            rhat_val = summary.loc[pop_term, "R_hat"]
            pop_param_results.append({
                "parameter": pop_term,
                "true": true_val,
                "estimate": middle,
                "AE": abs_error,
                "lower": lower,
                "upper": upper,
                "w_in_interval": w_in_interval,
                "r_hat": rhat_val
            })
    pop_results = pd.DataFrame(pop_param_results)
    pop_results.to_csv(f"{output_directory}/beta_sigma_results.csv", index=False)
    return pop_results


def get_pk_pd_true_values(df_true_pkpd): # set ground truths
    A_true = 0.5 # this is the fixed version
    c_true = df_true_pkpd['c'].values
    gamma_true = df_true_pkpd['gamma'].values
    return A_true, c_true, gamma_true


def save_patient_results(df_fit, df_true, summary, N, output_directory, ids):
    params = ['A', 'c', 'gamma']
    ci_table = {}
    A_true, c_true, gamma_true = get_pk_pd_true_values(df_true)
    for p in params:
        if p == 'A':
            true_values = A_true
        elif p == 'c':
            true_values = c_true
        elif p == 'gamma':
            true_values = gamma_true
        else:
            raise ValueError(f"Unknown parameter: {p}")
        # Get R_hat for each patient for each variable
        rhat_series = summary.loc[summary.index.str.startswith(p + '['), 'R_hat']

        # Generate Confidence Intervals and Calculate Error
        cols = [col for col in df_fit.columns if col.startswith(p + '[')]
        ci_table[p] = df_fit[cols].quantile([0.025, 0.50, 0.975])
        lower, middle, upper, within, coverage = gen_sum_values(ci_table[p], true_values)
        error = np.abs(true_values - middle)

        patient_param_results = pd.DataFrame({
            'Patient': np.arange(1, N + 1),
            'true': true_values,
            'estimate': middle,
            'AE': error,
            'lower': lower,
            'upper': upper,
            'w_in_interval': within,
            'r_hat': rhat_series.values
        })
        patient_results = pd.concat(patient_param_results, names=['parameter'])
        patient_results.to_csv(f"{output_directory}/patient_results_{p}.csv")


def plot_results(fit, summary, l_obs, output_directory):
    import arviz as az
    import numpy as np
    import matplotlib.pyplot as plt

    # Assume:
    # - fit is your CmdStanPy CmdStanMCMC object
    # - L_obs is an (N, T_max) NumPy array from your input data

    # Convert CmdStanPy output to ArviZ InferenceData
    idata = az.from_cmdstanpy(posterior=fit)

    # Extract L_rep draws: L_rep_to_arrange shape (n_draws, N, T_max)
    L_rep_to_arrange = idata.posterior["L_rep"].values  # dims: (chain, draw, N, T_max)
    print("L_rep shape: ", L_rep_to_arrange.shape)
    n_chains, n_draws, N, T_max = L_rep_to_arrange.shape
    L_rep_draws = L_rep_to_arrange.reshape(n_chains * n_draws, N, T_max)
    # Flatten chain & draw dims

    # Compute posterior summaries for L_rep
    L_rep_mean = np.mean(L_rep_draws, axis=0)
    L_rep_lower = np.percentile(L_rep_draws, 2.5, axis=0)
    L_rep_upper = np.percentile(L_rep_draws, 97.5, axis=0)

    # extract residuals
    residual_to_arrange = idata.posterior["residual"].values
    print("residual shape: ", residual_to_arrange.shape)
    residual_draws = residual_to_arrange.reshape(n_chains * n_draws, N, T_max)
    residual_mean = np.mean(residual_draws, axis=0)




    # Plot side-by-side for each patient
    N, T_max = l_obs.shape
    time = np.arange(T_max)

    for n in range(N):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

        # Left: observed
        axes[0].plot(time[:], l_obs[n], 'o-', label="Observed")
        axes[0].set_title(f"Patient {n + 1} - Observed")
        axes[0].set_xlabel("Time index")
        axes[0].set_ylabel("Rate")

        # Right: posterior predictive median & CI
        axes[1].plot(time, L_rep_mean[n], color="C1", label="Predicted median")
        axes[1].fill_between(time, L_rep_lower[n], L_rep_upper[n],
                             color="black", alpha=0.3, label="95% CI")
        axes[1].set_title(f"Patient {n + 1} - Posterior Predictive")
        axes[1].set_xlabel("Time index")

        for ax in axes:
            ax.legend()
            ax.grid(True)
        plt.savefig(f"{output_directory}/patient_{n}.png", dpi=300, bbox_inches="tight")  # save as PNG
        plt.tight_layout()
        plt.show()


        plt.plot(time[:], residual_mean[n], label="residual")
        plt.legend()
        plt.title(f"Patient {n + 1} residual (natural scale) obs vs est")
        plt.xlabel("Time index")
        plt.ylabel("residual")
        plt.show()

def sample_patients(
        df: pd.DataFrame,
        *, # all= variables after this must be named explicitly
        id_col: str = "sid",
        total_patients: int,
        ) -> pd.DataFrame:
    max_patients = len(np.unique(df["sid"].values))
    # Sample patient IDs stratified by Rx
    selected_ids = []
    random.seed(42)

    N = total_patients
    low, high = 1, max_patients


    # integers in [low, high] (inclusive)
    selected_ids = random.sample(range(low, high + 1), k=N)  # N <= high - low + 1

    # Return ALL rows for those patients
    out = df[df[id_col].isin(selected_ids)].copy()
    return out

def sample_patients_by_rx(
    df: pd.DataFrame,
    *,
    id_col: str = "subject_id",
    rx_col: str = "Rx",
    n_by_rx: dict[int, int] | None = None,
    total_patients: int | None = 4,
    props: dict[int, float] | None = {1: .75, 0: .25},
    replace: bool = False,
    random_state: int | None = 42,
    strict: bool = True,
    conflict: str = "error",   # "error" | "mode" | "first"
    shuffle_rows: bool = False
) -> pd.DataFrame:
    """
    Patient-level stratified sampling by Rx type (0/1).

    - Selects patient IDs to meet desired counts/proportions by Rx.
    - Returns ALL rows for the chosen patient IDs.

    Parameters
    ----------
    id_col : str
        Patient identifier column.
    rx_col : str
        Rx indicator column (e.g., 0/1).
    n_by_rx : dict[int, int] | None
        Exact patient counts per Rx, e.g., {1: 75, 0: 25}. (Takes precedence)
    total_patients : int | None
        Total number of patients (used with `props` if `n_by_rx` not given).
    props : dict[int, float] | None
        Proportions by Rx summing to 1.0, e.g., {1: 0.75, 0: 0.25}.
    replace : bool
        Sample patient IDs with replacement (rare).
    strict : bool
        If False, clip requested counts to what's available instead of raising.
    conflict : {"error","mode","first"}
        How to handle patients that appear with multiple Rx values:
        - "error": raise with a preview of offending IDs.
        - "mode": assign the patient to the Rx they appear in most; ties -> smallest Rx.
        - "first": take the first Rx encountered for that patient.
    shuffle_rows : bool
        Shuffle the returned rows.

    Returns
    -------
    DataFrame
        All rows for the selected patient IDs.
    """
    rng = np.random.default_rng(random_state)

    # Build a patient->Rx map
    # Count rows per (patient, Rx)
    df.columns = df.columns.str.strip()
    counts = (
        df.groupby([id_col, rx_col], dropna=False)
          .size()
          .rename("n")
          .reset_index()
    )

    # Resolve conflicts (patients with >1 Rx)
    def resolve_conflicts(tbl: pd.DataFrame) -> pd.DataFrame:
        # tbl has columns [id_col, rx_col, n]
        if conflict == "error":
            multi = tbl.groupby(id_col)[rx_col].nunique()
            bad = multi[multi > 1].index
            if len(bad) > 0:
                preview = (
                    tbl[tbl[id_col].isin(bad)]
                    .sort_values([id_col, "n"], ascending=[True, False])
                    .head(12)
                )
                raise ValueError(
                    f"Some patients have multiple Rx values; resolve or choose conflict!='error'. "
                    f"Example rows:\n{preview}"
                )
            # Unique by construction
            keep = tbl.sort_values([id_col, "n"], ascending=[True, False]) \
                      .drop_duplicates(subset=[id_col], keep="first")
            return keep[[id_col, rx_col]]
        elif conflict == "mode":
            # pick Rx with max 'n'; ties -> smallest Rx
            idx = (
                tbl.sort_values(["n", rx_col], ascending=[False, True])
                   .groupby(id_col, as_index=False)
                   .head(1)
            )
            return idx[[id_col, rx_col]]
        elif conflict == "first":
            firsts = tbl.drop_duplicates(subset=[id_col], keep="first")
            return firsts[[id_col, rx_col]]
        else:
            raise ValueError("conflict must be one of {'error','mode','first'}")

    patient_rx = resolve_conflicts(counts)

    # Determine target counts (per Rx)
    if n_by_rx is not None:
        targets = {int(k): int(v) for k, v in n_by_rx.items()}
    else:
        if total_patients is None or props is None:
            raise ValueError("Provide n_by_rx OR (total_patients AND props).")
        if not np.isclose(sum(props.values()), 1.0, atol=1e-6):
            raise ValueError("props must sum to 1.0")
        rx_vals = list(props.keys())
        raw = {rx: total_patients * props[rx] for rx in rx_vals}
        floors = {rx: int(np.floor(v)) for rx, v in raw.items()}
        remainder = total_patients - sum(floors.values())
        frac_order = sorted(rx_vals, key=lambda r: raw[r] - floors[r], reverse=True)
        targets = floors.copy()
        for rx in frac_order[:remainder]:
            targets[rx] += 1

    # Sample patient IDs stratified by Rx
    selected_ids = []
    for rx_val, need in targets.items():
        pool_ids = patient_rx.loc[patient_rx[rx_col] == rx_val, id_col].unique()
        available = len(pool_ids)
        take = need

        if not replace and take > available:
            if strict:
                raise ValueError(
                    f"Requested {take} patients with Rx={rx_val}, only {available} available."
                )
            else:
                take = available  # clip

        chosen = rng.choice(pool_ids, size=take, replace=replace)
        selected_ids.extend(chosen.tolist())

    # Return ALL rows for those patients
    out = df[df[id_col].isin(selected_ids)].copy()

    # Optional shuffle
    if shuffle_rows:
        out = out.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Sanity check: unique patients selected matches requested (unless clipped)
    # (This counts unique patients, not rows.)
    # You can uncomment these asserts in your own codebase:
    assert out[id_col].nunique() == len(set(selected_ids)) # last minute check

    return out



def init_fn_simple(data, rng=np.random.default_rng()):
    """
    Minimal, stable inits for the pkpd SDE model with A_fixed.
    Expects `data` to contain: N, T_max, T_i, L_obs, age, sofa
    """
    N      = int(data["N"])
    T_max  = int(data["T_max"])
    T_i    = np.asarray(data["T_i"], dtype=int)
    L_obs  = np.asarray(data["L_obs_raw"], dtype=float)

    # Natural-history SDE starts
    init = {}
    """
    init = dict(
        gamma       = float(abs(rng.normal(0.10, 0.03))),
        H           = float(max(1e-3, rng.normal(1.0, 0.5))),
        alpha       = float(abs(rng.normal(0.10, 0.03))),
        delta       = float(abs(rng.normal(0.05, 0.02))),
        sigma_early = float(abs(rng.normal(0.30, 0.10))),
        sigma_late  = float(abs(rng.normal(0.05, 0.02))),
        tau         = float(abs(rng.normal(24.0, 6.0))),
        sigma_L     = float(abs(rng.normal(0.30, 0.10))),
    )
    """
    init["sigma_L"]     = float(abs(rng.normal(0.30, 0.10)))
    # PD: center exactly on your natural-scale means
    init["beta_c_0"]    = float(np.log(3.0) + rng.normal(0, 0.05))
    init["beta_c_age"]  = 0.001
    init["beta_c_sofa"] = 0.001
    init["sigma_c"]     = float(abs(rng.normal(0.20, 0.05)))
    init["c_raw"]       = rng.normal(0.0, 0.1, size=N).tolist()

    init["beta_gamma_0"]    = float(np.log(4.0) + rng.normal(0, 0.05))
    init["beta_gamma_age"]  = 0.001
    init["beta_gamma_sofa"] = 0.001
    init["sigma_gamma"]     = float(abs(rng.normal(0.20, 0.05)))
    init["gamma_raw"]       = rng.normal(0.0, 0.1, size=N).tolist()

    return init
"""
# L0: initialize to small positive values, nudged toward observed rate
L0 = np.full((N, T_max), 1e-2, dtype=float)
for n in range(N):
    Ti = T_i[n]
    if Ti == 0:
        continue
    # Clamp observed rates for stability; fill only observed window
    L0[n, :Ti] = np.clip(L_obs[n, :Ti], 1e-3, 3.0)
    # Ensure first state is small-ish
    L0[n, 0] = max(L0[n, 0], 1e-2)
init["L0"] = L0.tolist()
"""


def build_l0_l_obs_and_dose_matrices(
    sim_data: pd.DataFrame,
    T_max: int = 85,
    *,
    id_col: str = "sid",
    time_col: str = "t",
    l_col: str = "L",
    dose_col: str = "A",
    l0_col: str = "L0",
    fill_value: float = 0.0,
    id_order=None,
):


    # Validate required columns
    for col in (id_col, time_col, l_col, dose_col, l0_col):
        if col not in sim_data.columns:
            raise KeyError(f"Expected column '{col}' in sim_data.")

    # Sort by (id, time) for stable, reproducible filling
    df = sim_data[[id_col, time_col, l0_col, l_col, dose_col]].copy()
    df = df.sort_values([id_col, time_col], kind="mergesort")

    # Determine row order (patient IDs)
    if id_order is not None:
        present = set(df[id_col].unique())
        ids = np.array([sid for sid in id_order if sid in present])
    else:
        ids = df[id_col].drop_duplicates().to_numpy()

    N = len(ids)

    # Allocate outputs (padded)
    l0    = np.full((N, T_max), fill_value, dtype=float)
    l_obs = np.full((N, T_max), fill_value, dtype=float)
    dose  = np.full((N, T_max), fill_value, dtype=float)
    T_i   = np.zeros(N, dtype=int)

    # Fill rows
    for i, sid in enumerate(ids):
        sub = df.loc[df[id_col] == sid, [time_col,l0_col , l_col, dose_col]]
        # sub is already time-sorted
        k = min(len(sub), T_max)
        if k > 0:
            l0[i, :k]    = sub[l0_col].to_numpy()[:k]
            l_obs[i, :k] = sub[l_col].to_numpy()[:k]
            dose[i, :k]  = sub[dose_col].to_numpy()[:k]
        T_i[i] = k
    # print(l0[:5, :10])
    #print("shape[1] of l_obs",l_obs.shape[1])
    return N, T_max,l0 , l_obs, dose, T_i, ids



if __name__ == "__main__":
    input_directory = "long_data_w_nh"
    input_file = os.path.join(f"{input_directory}/trialDataDoseChanging.csv")
    input_df = pd.read_csv(input_file)
    adjusted_patient_input = sample_patients(input_df,total_patients=5)
    age = np.unique(adjusted_patient_input["age"])
    sofa = np.unique(adjusted_patient_input["sofa"])
    N, T_max,l0 , l_obs, dose, per_patient_length, ids  = build_l0_l_obs_and_dose_matrices(adjusted_patient_input)
    print("number of patients in sampled dataset: ", N)

    num_threads = 1
    grain_size = N / (6 * num_threads) # 6 = num desired chunks per thread
    beta_sigma_true_values = {
        "beta_A_0": .5,
        "beta_A_age": 0,
        "beta_A_sofa": 0,
        "beta_c_0": 3,
        "beta_c_age": 0.1,
        "beta_c_sofa": 0.15,
        "beta_gamma_0": 4,
        "beta_gamma_age": 0.08,
        "beta_gamma_sofa": 0.12
    }

    model_data = {
        "T_max": T_max,
        "N": N,
        "T_i": per_patient_length,
        "L0": l0,
        "L_obs_raw": l_obs,
        "dose": dose,
        "age": age,
        "sofa": sofa,
        "dt": 2,
        "A_fixed": .5,
        "gamma_fixed": .25,
        "H_fixed": 1,
        "alpha_fixed": .15,
        "delta_fixed": .05,
        "sigma_early_fixed": .15,
        "sigma_late_fixed": .03,
        "tau_fixed": 40,
        "grainsize": 14
    }
    stan_specs = {
        "chains": 1,
        "sampling": 1000,
        "warmup": 2000,
        "show_console": True,
        "force_compile": True,
        "adapt_delta": .95,
        "inits": init_fn_simple(model_data),
        "parallel_chains": 4,
        "threads_per_chain": 4,
        "num_threads": "1",
        "pd_only_bool": True
    }

    N = model_data["N"]
    T_max = model_data["T_max"]
    T_i = np.asarray(model_data["T_i"]) # per patient length
    L_obs = np.asarray(model_data["L_obs_raw"])
    dose = np.asarray(model_data["dose"])
    age = np.asarray(model_data["age"])
    sofa = np.asarray(model_data["sofa"])

    # Invariants that must hold:
    assert L_obs.shape == (N, T_max)
    assert dose.shape == (N, T_max)
    assert age.shape[0] == N and sofa.shape[0] == N
    assert T_i.shape[0] == N
    assert T_i.min() >= 1
    assert T_i.max() <= T_max, "Found T_i > T_max — pad matrices or recompute T_max"

    # Optional: find offenders
    bad = np.where(T_i > T_max)[0]
    if bad.size:
        print("Patients with T_i > T_max:", bad, "T_i[bad] =", T_i[bad], "T_max =", T_max)

    os.environ["STAN_NUM_THREADS"] = stan_specs['num_threads']
    print("STAN_NUM_THREADS =", os.environ.get("STAN_NUM_THREADS"))
    # Compile and sample
    model = CmdStanModel(stan_file='current_model/pd.stan',
                         cpp_options={'STAN_THREADS': True}, force_compile=True)

    #inits_list = [init_fn_simple(model_data) for _ in range(4)]
    fit = model.sample(data=model_data,
                       chains=stan_specs['chains'],
                       iter_sampling=stan_specs['sampling'],
                       iter_warmup=stan_specs['warmup'],
                       show_console=stan_specs['show_console'],
                       adapt_delta=stan_specs['adapt_delta'],
                       inits=stan_specs['inits'])
    # parallel chains
    # threads per chain
    output_directory = ""
    current_directories = list_directories_in_current_directory()
    for i in range(1,100):
        new_directory = f"results_test_{i}"
        if new_directory in current_directories:
            print(f"'{new_directory}' found in the list.")
        else:
            output_directory = new_directory
            os.makedirs(output_directory, exist_ok=True)
            break
    assert len(output_directory) > 3

    df_fit = fit.draws_pd()
    summary = fit.summary()

    plot_results(fit, summary, l_obs, output_directory)

    #save_patient_results(df_fit,"",N,output_directory,ids)

    save_population_results(df_fit,summary, beta_sigma_true_values, output_directory, stan_specs["pd_only_bool"])
    # parallel chains
    # threads per chain