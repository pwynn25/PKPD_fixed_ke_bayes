functions {
  // 1 - s(X) Hill (inhibitory form) in log-space
  // s_c(X) = 1 / (1 + (C/X)^gamma);   1 - s_c = inv_logit(-gamma*(logX - logC))
  real drug_effect(real logX, real C, real gamma) {
    if (logX < -1e12) {
        reject("concentration not being handled correctly, current conc: ", exp(logX));
    }
    else {
      real log_r = gamma * (log(C) - logX);
      real sX = 1 - inv_logit(-log_r);
      return sX;
    }
  }
}

data {
  int<lower=1> N;                 // patients
  int<lower=2> T_max;             // max time points across patients
  array[N] int<lower=1> T_i;      // per-patient observed lengths (ragged, <= T_max)

  // ---- Deterministic Natural History ----
  matrix[N,T_max] L0;

  // Observed continuous event rate (intensity), padded; only first T_i[n] used
  matrix[N, T_max] L_obs_raw;     // units: events per hour; contains zeros

  // Doses per interval (padding convention matches L_obs)
  matrix[N, T_max] dose;

  // Covariates
  vector[N] age;
  vector[N] sofa;

  // Known PK autoregressive coefficient per step (e.g., 0.5) and fixed step size dt (hours)
  real<lower=0, upper=1> A_fixed;
  real<lower=0> dt;               // e.g., dt = 2 for two-hour grid
}

transformed data {
  // Deterministic latent baseline disease path (NH fixed)
  // Use a matrix for convenience; only 1..T_i[n] are used.
  matrix[N, T_max] L_obs;     // units: events per hour; does not contain zeros
  // Center covariates (helps geometry)
  real age_mean  = mean(age);
  real sofa_mean = mean(sofa);
  vector[N] age_c  = age  - age_mean;
  vector[N] sofa_c = sofa - sofa_mean;

  matrix<lower=0>[N,T_max] X_n;
  // Put a floor on the observed data and generate concentration matrix
  for (n in 1:N) {
    X_n[n,1] = 0.0;
    L_obs[n,1] = 1e-12;
    for (tt in 2:T_max) {
        //print("L_obs_raw: ", L_obs_raw[n,tt]);
        L_obs[n,tt] = fmax(L_obs_raw[n,tt], 1e-12);
        X_n[n,tt] = A_fixed * X_n[n, tt - 1] + dose[n,tt];
    }
  }
}

parameters {
  // --- PD regression for C and gamma (patient-specific) ---
  real<lower=0> beta_c_0;                  // log C intercept
  real beta_c_age;                // log C slope (age)
  real beta_c_sofa;               // log C slope (SOFA)
  real<lower=0> sigma_c;          // SD of patient random effect on log C
  vector[N] c_raw;                // patient RE ~ N(0,1)

  real<lower=0> beta_gamma_0;              // log gamma_PD intercept
  real beta_gamma_age;            // log gamma_PD slope (age)
  real beta_gamma_sofa;           // log gamma_PD slope (SOFA)
  real<lower=0> sigma_gamma;      // SD of patient random effect on log gamma_PD
  vector[N] gamma_raw;            // patient RE ~ N(0,1)

  // Observation noise on continuous rate
  real<lower=1e-3, upper=1> sigma_L;          // lognormal SD for L_obs
}

transformed parameters {
  // Patient-level PD parameters
  vector[N] C;
  vector<lower=0>[N] gamma_patient;
  for (n in 1:N) {
    C[n]             = beta_c_0 + beta_c_age * age_c[n] + beta_c_sofa * sofa_c[n]
                       + sigma_c * c_raw[n];
    gamma_patient[n] = exp(beta_gamma_0 + beta_gamma_age * age_c[n]
                            + beta_gamma_sofa * sofa_c[n]
                            + sigma_gamma * gamma_raw[n]);
    //print("beta_gamma_0 for patient ", n, ": ", beta_gamma_0);
    //print("patient ", n, " PD parameters:");
    //print("c:", C[n], " gamma_patient: ", gamma_patient[n]);
  }
}

model {
  // --- Priors for PD (weakly-informative; adjust as you like) ---
  beta_c_0    ~ normal(3, 0.5);
  beta_c_age ~ normal(0, 0.25);
  beta_c_sofa ~ normal(0, 0.25);
  sigma_c     ~ normal(0, 0.5);     // half-Normal via <lower=0>
  c_raw       ~ std_normal();

  beta_gamma_0    ~ normal(4, 0.5);
  beta_gamma_age  ~ normal(0, 0.25);
  beta_gamma_sofa ~ normal(0, .25);
  sigma_gamma     ~ normal(0, 0.5);
  gamma_raw       ~ std_normal();

  // Observation noise prior
  sigma_L ~ normal(.001, .001);

  for (n in 1:N) {
    for (tt in 2:T_i[n]) {
      real logX;
      real sX;
      real lambda_est;
      if (X_n[n,tt - 1] > 0) {
        logX = log( /* your PK amount */ X_n[n,tt - 1]);
        sX   = drug_effect(logX, C[n], gamma_patient[n]);
      }
      else {
        sX   = 1.0;
      }
      if (L0[n,tt] < 0) {
       reject("error in the deterministic natural history", "      patient(n): ", n, "time(tt): ", tt);
      }
      else {
        lambda_est = fmax(L0[n,tt] * sX, 1e-12);
      }
      L_obs[n, tt] ~ lognormal(log(lambda_est), sigma_L);
    }
  }
}

generated quantities {
  matrix[N, T_max] L_rep;
  matrix[N, T_max] residual;            // raw scale: y - y_rep
  matrix[N, T_max] log_residual;        // log scale: log(y) - log(y_rep)
  matrix[N, T_max] z_residual;          // standardized: (log(y) - log(lambda)) / sigma_L
  matrix[N, T_max] lambda_hat;          // model mean on original scale (up to T_i[n])
  vector<lower=0, upper=1>[N] mean_PD_effect_n;
  real<lower=0, upper=1> mean_PD_effect;

  {
    real acc = 0;

    // zero-fill all
    for (n in 1:N)
      for (tt in 1:T_max) {
        L_rep[n, tt]      = 0;
        residual[n, tt]   = 0;
        log_residual[n, tt]= 0;
        z_residual[n, tt] = 0;
        lambda_hat[n, tt] = 0;
      }

    for (n in 1:N) {
      int Ti = T_i[n];
      vector[Ti] Xn;
      Xn[1] = fmax(dose[n,1], 1e-12);
      for (tt in 2:Ti)
        Xn[tt] = fmax(A_fixed * Xn[tt-1] + dose[n,tt], 1e-12);

      real acc_n = 0;
      for (tt in 2:Ti) {
        real logX      = log(Xn[tt] + 1e-12); // safe due to fmax
        // you need to understand this part better, C[n] may be a posterior distribution
        real sX        = drug_effect(logX, C[n], gamma_patient[n]);
        real lambda    = fmax(1e-12, L0[n, tt] * sX);
        real log_lambda = log(lambda);

        lambda_hat[n, tt] = lambda;
        L_rep[n, tt]      = lognormal_rng(log_lambda, sigma_L);

        // residuals
        residual[n, tt]     = L_obs[n, tt] - L_rep[n, tt];
        log_residual[n, tt] = log(L_obs[n, tt]) - log_lambda;
        z_residual[n, tt]   = log_residual[n, tt] / .2;

        acc    += sX;
        acc_n  += sX;
      }
      mean_PD_effect_n[n] = acc_n / Ti;
    }
    mean_PD_effect = acc / (sum(T_i));
  }
  // Pk Pd Estimation
  vector[N] C_generated;
  vector[N] gamma_generated;

  for (i in 1:N) {
    C_generated[i] = beta_c_0 + beta_c_age * age_c[i] + beta_c_sofa * sofa_c[i] + sigma_c * c_raw[i];
    gamma_generated[i] = exp(beta_gamma_0 + beta_gamma_age * age_c[i] + beta_gamma_sofa * sofa_c[i] + sigma_gamma * gamma_raw[i]);
    //for (t in 1:T) {
      //real x_safe = x[t] + 1e-6;
      //real log_r = gamma[i] * (logC[i] - log(x_safe));
      //real sX = 1 - inv_logit(-log_r);
    //}
  }
}