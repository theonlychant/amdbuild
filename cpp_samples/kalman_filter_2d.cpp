#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

struct KalmanState {
    double position = 0.0;
    double velocity = 0.0;
    double p00 = 10.0;
    double p01 = 0.0;
    double p10 = 0.0;
    double p11 = 4.0;
};

void predict(KalmanState& state, double dt, double acceleration_variance) {
    if (!(dt > 0.0) || acceleration_variance < 0.0 ||
        !std::isfinite(dt) || !std::isfinite(acceleration_variance)) {
        throw std::invalid_argument("prediction requires positive dt and nonnegative finite noise");
    }

    const double old_p00 = state.p00;
    const double old_p01 = state.p01;
    const double old_p10 = state.p10;
    const double old_p11 = state.p11;
    const double dt_squared = dt * dt;
    const double dt_cubed = dt_squared * dt;
    const double dt_fourth = dt_squared * dt_squared;
    const double q = acceleration_variance;

    state.position += dt * state.velocity;
    state.p00 = old_p00 + dt * (old_p01 + old_p10) + dt_squared * old_p11 +
                q * dt_fourth / 4.0;
    state.p01 = old_p01 + dt * old_p11 + q * dt_cubed / 2.0;
    state.p10 = old_p10 + dt * old_p11 + q * dt_cubed / 2.0;
    state.p11 = old_p11 + q * dt_squared;
}

void update_position(KalmanState& state, double measurement, double measurement_variance) {
    if (!(measurement_variance > 0.0) || !std::isfinite(measurement) ||
        !std::isfinite(measurement_variance)) {
        throw std::invalid_argument("measurement and variance must be finite; variance must be positive");
    }

    const double innovation_variance = state.p00 + measurement_variance;
    if (!(innovation_variance > 0.0) || !std::isfinite(innovation_variance)) {
        throw std::domain_error("innovation covariance must be positive and finite");
    }
    const double gain_position = state.p00 / innovation_variance;
    const double gain_velocity = state.p10 / innovation_variance;
    const double innovation = measurement - state.position;
    state.position += gain_position * innovation;
    state.velocity += gain_velocity * innovation;

    // Joseph form preserves covariance symmetry and positive semidefiniteness better.
    const double residual_map = 1.0 - gain_position;
    const double old_p00 = state.p00;
    const double old_p01 = state.p01;
    const double old_p10 = state.p10;
    const double old_p11 = state.p11;
    const double noise = measurement_variance;
    state.p00 = residual_map * residual_map * old_p00 + gain_position * gain_position * noise;
    state.p01 = residual_map * (old_p01 - gain_velocity * old_p00) +
                gain_position * gain_velocity * noise;
    state.p10 = residual_map * (old_p10 - gain_velocity * old_p00) +
                gain_velocity * gain_position * noise;
    state.p11 = old_p11 - gain_velocity * (old_p01 + old_p10) +
                gain_velocity * gain_velocity * old_p00 +
                gain_velocity * gain_velocity * noise;
}

void check_covariance(const KalmanState& state) {
    const double determinant = state.p00 * state.p11 - state.p01 * state.p10;
    if (!std::isfinite(determinant) || state.p00 < -1e-12 || state.p11 < -1e-12 ||
        std::abs(state.p01 - state.p10) > 1e-10 || determinant < -1e-10) {
        throw std::runtime_error("Kalman covariance lost symmetry or positive semidefiniteness");
    }
}

int main() {
    try {
        const std::vector<double> measurements{0.9, 1.8, 2.7, 3.8, 4.9};
        constexpr double dt = 1.0;
        constexpr double acceleration_variance = 0.1;
        constexpr double measurement_variance = 0.25;
        KalmanState state;
        const double initial_position_variance = state.p00;

        for (const double measurement : measurements) {
            predict(state, dt, acceleration_variance);
            update_position(state, measurement, measurement_variance);
            check_covariance(state);
        }

        if (std::abs(state.position - measurements.back()) > 0.3 ||
            !(state.p00 < initial_position_variance)) {
            throw std::runtime_error("filter failed to track measurements or reduce uncertainty");
        }
        std::cout << "Kalman checks passed; position " << state.position
                  << ", velocity " << state.velocity << ", position variance " << state.p00 << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Kalman filter test failed: " << error.what() << '\n';
        return 1;
    }
}