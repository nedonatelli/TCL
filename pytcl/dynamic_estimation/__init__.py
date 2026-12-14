"""
Dynamic state estimation algorithms.

This module provides filtering and smoothing algorithms for state estimation:
- Kalman filter family (KF, EKF, UKF, CKF, etc.)
- Square-root Kalman filters (numerically stable)
- Interacting Multiple Model (IMM) estimator
- Particle filters (bootstrap)
- Smoothers (RTS, fixed-lag, fixed-interval, two-filter)
- Information filters (standard and square-root)
"""

# Import submodules for easy access
from pytcl.dynamic_estimation import kalman, particle_filters

# Information filter
from pytcl.dynamic_estimation.batch_estimation import (
    BatchLSLMResult,
    BatchLSResult,
    batch_ls_lin_meas_lin_dyn,
    batch_ls_nonlin_meas_lin_dyn,
    batch_ls_nonlin_meas_lin_dyn_lm,
    batch_ls_nonlin_meas_nonlin_dyn,
    batch_ls_nonlin_meas_nonlin_dyn_lm,
    two_point_diff_init,
)

# Batch and interval smoothers
from pytcl.dynamic_estimation.batch_smoothers import (
    BatchSmootherResult,
    EKalmanBatchSmootherResult,
    FIRSmootherCoeffs,
    FPInfoBatchSmootherResult,
    FPInfoIntervalSmootherResult,
    KalmanIntervalSmootherResult,
    SqrtCubKalBatchSmootherResult,
    SqrtInfoBatchSmootherResult,
    ekalman_batch_smoother,
    fp_info_batch_smoother,
    fp_info_interval_smoother,
    kalman_batch_smoother,
    kalman_fir_smoother,
    kalman_fir_smoother_coeffs,
    kalman_interval_smoother,
    sqrt_cub_kal_batch_smoother,
    sqrt_info_batch_smoother,
)

# Typed configuration Structs
from pytcl.dynamic_estimation.configs import (
    GaussianSumConfig,
    IMMConfig,
    RBPFConfig,
)

# Gaussian Sum Filter
from pytcl.dynamic_estimation.gaussian_sum_filter import (
    GaussianComponent,
    GaussianSumFilter,
    gaussian_sum_filter_predict,
    gaussian_sum_filter_update,
)

# IMM estimator
from pytcl.dynamic_estimation.imm import (
    IMMEstimator,
    IMMPrediction,
    IMMState,
    IMMUpdate,
    MultipleModelUpdate,
    imm_predict,
    imm_predict_update,
    imm_update,
    multiple_model_pred,
    multiple_model_update,
)
from pytcl.dynamic_estimation.information_filter import (
    ESRIFPrediction,
    ESRIFUpdateResult,
    InformationFilterResult,
    InformationState,
    SRIFResult,
    SRIFState,
    esrif_predict,
    esrif_update,
    fuse_information,
    information_filter,
    information_to_state,
    srif_filter,
    srif_predict,
    srif_update,
    state_to_information,
)

# Square-root Kalman filters
# Cubature Kalman filter
# Unscented Kalman filter
# Extended Kalman filter
# Linear Kalman filter
from pytcl.dynamic_estimation.kalman import (
    KalmanPrediction,
    KalmanState,
    KalmanUpdate,
    SigmaPoints,
    SRKalmanPrediction,
    SRKalmanState,
    SRKalmanUpdate,
    UDState,
    ckf_predict,
    ckf_spherical_cubature_points,
    ckf_update,
    ekf_predict,
    ekf_predict_auto,
    ekf_update,
    ekf_update_auto,
    information_filter_predict,
    information_filter_update,
    iterated_ekf_update,
    kf_predict,
    kf_predict_update,
    kf_smooth,
    kf_update,
    numerical_jacobian,
    sigma_points_julier,
    sigma_points_merwe,
    sr_ukf_predict,
    sr_ukf_update,
    srkf_predict,
    srkf_predict_update,
    srkf_update,
    ud_factorize,
    ud_predict,
    ud_reconstruct,
    ud_update,
    ukf_predict,
    ukf_update,
    unscented_transform,
)

# Particle filters
from pytcl.dynamic_estimation.particle_filters import (
    ParticleState,
    bootstrap_pf_predict,
    bootstrap_pf_step,
    bootstrap_pf_update,
    effective_sample_size,
    gaussian_likelihood,
    gaussian_log_likelihood,
    initialize_particles,
    particle_covariance,
    particle_mean,
    resample_multinomial,
    resample_residual,
    resample_systematic,
)

# Performance prediction
from pytcl.dynamic_estimation.performance_prediction import (
    PriorModel,
    RiccatiResult,
    TrackPurityResult,
    correct_assoc_prob_approx,
    disc_prior_p_model,
    fim_post_no_clutter,
    fim_pred_no_clutter,
    lin_target_is_untrackable,
    pcrlb_pred_add,
    pcrlb_update_add_no_clutter,
    riccati_post_no_clutter,
    riccati_pred_no_clutter,
    track_purity_lin_approx,
)

# Rao-Blackwellized Particle Filter
from pytcl.dynamic_estimation.rbpf import (
    RBPFFilter,
    RBPFParticle,
    rbpf_predict,
    rbpf_update,
)

# Smoothers
from pytcl.dynamic_estimation.smoothers import (
    FixedLagResult,
    RTSResult,
    SmoothedState,
    fixed_interval_smoother,
    fixed_lag_smoother,
    rts_smoother,
    rts_smoother_single_step,
    two_filter_smoother,
)

# Re-export commonly used functions at the top level


__all__ = [
    # Submodules
    "kalman",
    "particle_filters",
    # Typed configs
    "IMMConfig",
    "GaussianSumConfig",
    "RBPFConfig",
    # Smoothers
    "SmoothedState",
    "RTSResult",
    "FixedLagResult",
    "rts_smoother",
    "fixed_lag_smoother",
    "fixed_interval_smoother",
    "two_filter_smoother",
    "rts_smoother_single_step",
    # Batch and interval smoothers
    "BatchSmootherResult",
    "EKalmanBatchSmootherResult",
    "FIRSmootherCoeffs",
    "FPInfoBatchSmootherResult",
    "FPInfoIntervalSmootherResult",
    "KalmanIntervalSmootherResult",
    "SqrtCubKalBatchSmootherResult",
    "SqrtInfoBatchSmootherResult",
    "ekalman_batch_smoother",
    "fp_info_batch_smoother",
    "fp_info_interval_smoother",
    "kalman_batch_smoother",
    "kalman_fir_smoother",
    "kalman_fir_smoother_coeffs",
    "kalman_interval_smoother",
    "sqrt_cub_kal_batch_smoother",
    "sqrt_info_batch_smoother",
    # Performance prediction
    "PriorModel",
    "RiccatiResult",
    "TrackPurityResult",
    "correct_assoc_prob_approx",
    "disc_prior_p_model",
    "fim_post_no_clutter",
    "fim_pred_no_clutter",
    "lin_target_is_untrackable",
    "pcrlb_pred_add",
    "pcrlb_update_add_no_clutter",
    "riccati_post_no_clutter",
    "riccati_pred_no_clutter",
    "track_purity_lin_approx",
    # Information filter
    "InformationState",
    "InformationFilterResult",
    "BatchLSLMResult",
    "BatchLSResult",
    "batch_ls_lin_meas_lin_dyn",
    "batch_ls_nonlin_meas_lin_dyn",
    "batch_ls_nonlin_meas_lin_dyn_lm",
    "batch_ls_nonlin_meas_nonlin_dyn",
    "batch_ls_nonlin_meas_nonlin_dyn_lm",
    "two_point_diff_init",
    "ESRIFPrediction",
    "ESRIFUpdateResult",
    "SRIFState",
    "SRIFResult",
    "information_to_state",
    "state_to_information",
    "information_filter",
    "esrif_predict",
    "esrif_update",
    "srif_predict",
    "srif_update",
    "srif_filter",
    "fuse_information",
    # Linear KF
    "KalmanState",
    "KalmanPrediction",
    "KalmanUpdate",
    "kf_predict",
    "kf_update",
    "kf_predict_update",
    "kf_smooth",
    "information_filter_predict",
    "information_filter_update",
    # EKF
    "ekf_predict",
    "ekf_update",
    "numerical_jacobian",
    "ekf_predict_auto",
    "ekf_update_auto",
    "iterated_ekf_update",
    # UKF
    "SigmaPoints",
    "sigma_points_merwe",
    "sigma_points_julier",
    "unscented_transform",
    "ukf_predict",
    "ukf_update",
    # CKF
    "ckf_spherical_cubature_points",
    "ckf_predict",
    "ckf_update",
    # Square-root KF
    "SRKalmanState",
    "SRKalmanPrediction",
    "SRKalmanUpdate",
    "srkf_predict",
    "srkf_update",
    "srkf_predict_update",
    "UDState",
    "ud_factorize",
    "ud_reconstruct",
    "ud_predict",
    "ud_update",
    "sr_ukf_predict",
    "sr_ukf_update",
    # IMM
    "IMMState",
    "IMMPrediction",
    "IMMUpdate",
    "imm_predict",
    "imm_update",
    "imm_predict_update",
    "IMMEstimator",
    "MultipleModelUpdate",
    "multiple_model_pred",
    "multiple_model_update",
    # Particle filters
    # Gaussian Sum Filter
    "GaussianComponent",
    "GaussianSumFilter",
    "gaussian_sum_filter_predict",
    "gaussian_sum_filter_update",
    # Rao-Blackwellized Particle Filter
    "RBPFParticle",
    "RBPFFilter",
    "rbpf_predict",
    "rbpf_update",
    "ParticleState",
    "resample_multinomial",
    "resample_systematic",
    "resample_residual",
    "effective_sample_size",
    "bootstrap_pf_predict",
    "bootstrap_pf_update",
    "gaussian_likelihood",
    "gaussian_log_likelihood",
    "bootstrap_pf_step",
    "particle_mean",
    "particle_covariance",
    "initialize_particles",
]
