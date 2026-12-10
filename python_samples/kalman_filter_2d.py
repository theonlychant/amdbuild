"""Constant-velocity Kalman filter with scalar position measurements."""

from dataclasses import dataclass
import math


@dataclass
class State:
    position: float = 0.0
    velocity: float = 0.0
    p00: float = 10.0
    p01: float = 0.0
    p10: float = 0.0
    p11: float = 4.0


def predict(state, dt, acceleration_variance):
    if dt <= 0 or acceleration_variance < 0 or not all(
        math.isfinite(value) for value in (dt, acceleration_variance)
    ):
        raise ValueError("prediction requires positive dt and nonnegative finite noise")
    old_p00, old_p01, old_p10, old_p11 = state.p00, state.p01, state.p10, state.p11
    dt2 = dt * dt
    q = acceleration_variance
    state.position += dt * state.velocity
    state.p00 = old_p00 + dt * (old_p01 + old_p10) + dt2 * old_p11 + q * dt2 * dt2 / 4
    state.p01 = old_p01 + dt * old_p11 + q * dt2 * dt / 2
    state.p10 = old_p10 + dt * old_p11 + q * dt2 * dt / 2
    state.p11 = old_p11 + q * dt2


def update_position(state, measurement, measurement_variance):
    if measurement_variance <= 0 or not all(
        math.isfinite(value) for value in (measurement, measurement_variance)
    ):
        raise ValueError("measurement and variance must be finite; variance must be positive")
    innovation_variance = state.p00 + measurement_variance
    if innovation_variance <= 0 or not math.isfinite(innovation_variance):
        raise ValueError("innovation covariance must be positive and finite")
    gain_position = state.p00 / innovation_variance
    gain_velocity = state.p10 / innovation_variance
    innovation = measurement - state.position
    state.position += gain_position * innovation
    state.velocity += gain_velocity * innovation

    # Joseph form is more robust to floating-point loss of covariance symmetry.
    residual_map = 1.0 - gain_position
    old_p00, old_p01, old_p10, old_p11 = state.p00, state.p01, state.p10, state.p11
    noise = measurement_variance
    state.p00 = residual_map**2 * old_p00 + gain_position**2 * noise
    state.p01 = residual_map * (old_p01 - gain_velocity * old_p00) + gain_position * gain_velocity * noise
    state.p10 = residual_map * (old_p10 - gain_velocity * old_p00) + gain_velocity * gain_position * noise
    state.p11 = (
        old_p11
        - gain_velocity * (old_p01 + old_p10)
        + gain_velocity**2 * old_p00
        + gain_velocity**2 * noise
    )


def check_covariance(state):
    determinant = state.p00 * state.p11 - state.p01 * state.p10
    assert all(math.isfinite(value) for value in (state.p00, state.p01, state.p10, state.p11))
    assert state.p00 >= -1e-12 and state.p11 >= -1e-12
    assert abs(state.p01 - state.p10) <= 1e-10
    assert determinant >= -1e-10


def main():
    measurements = [0.9, 1.8, 2.7, 3.8, 4.9]
    state = State()
    initial_position_variance = state.p00
    for measurement in measurements:
        predict(state, dt=1.0, acceleration_variance=0.1)
        update_position(state, measurement, measurement_variance=0.25)
        check_covariance(state)
    assert abs(state.position - measurements[-1]) <= 0.3
    assert state.p00 < initial_position_variance
    print(
        "Python Kalman checks passed; "
        f"position {state.position:.4f}, velocity {state.velocity:.4f}, "
        f"position variance {state.p00:.4f}"
    )


if __name__ == "__main__":
    main()