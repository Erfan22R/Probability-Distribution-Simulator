"""Focused regression tests for the distribution-identification workflow."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from distributions import generate_samples
import identification
from identification import (
    BENCHMARK_SAMPLE_SIZES,
    BENCHMARK_SEEDS,
    DISTRIBUTION_ORDER,
    _model_bin_probabilities,
    _observed_probabilities,
    _bin_edges,
    _grouped_negative_log_likelihood,
    _split_samples,
    benchmark_identification,
    evaluate_samples,
    fit_grouped_mle,
    random_generator_spec,
    run_random_experiment,
    run_sample_size_study,
)


class IdentificationTests(unittest.TestCase):
    def test_split_is_seeded_disjoint_and_uses_requested_fraction(self) -> None:
        samples = np.arange(100, dtype=float)
        training, validation = _split_samples(samples, 0.2, 91)
        repeated_training, repeated_validation = _split_samples(samples, 0.2, 91)
        _, changed_validation = _split_samples(samples, 0.2, 92)
        np.testing.assert_array_equal(training, repeated_training)
        np.testing.assert_array_equal(validation, repeated_validation)
        self.assertFalse(np.array_equal(validation, changed_validation))
        self.assertEqual(len(training), 80)
        self.assertEqual(len(validation), 20)
        self.assertEqual(set(training).intersection(validation), set())
        self.assertEqual(set(training).union(validation), set(samples))

    def test_fit_receives_training_only_and_rmse_uses_validation(self) -> None:
        samples = generate_samples("normal", {"mu": 10.0, "sigma": 1.2}, 500, 101)
        expected_training, expected_validation = _split_samples(samples, 0.2, 23)
        original_fit = identification._fit_grouped_mle_with_diagnostics
        fitted_samples = []

        def capture_fit(name, fit_values, edges):
            fitted_samples.append(np.array(fit_values, copy=True))
            return original_fit(name, fit_values, edges)

        with patch.object(identification, "_fit_grouped_mle_with_diagnostics", side_effect=capture_fit):
            result = evaluate_samples(samples, seed=23)

        self.assertEqual(len(fitted_samples), len(DISTRIBUTION_ORDER))
        np.testing.assert_array_equal(result["edges"], _bin_edges(expected_training))
        for fit_values in fitted_samples:
            np.testing.assert_array_equal(fit_values, expected_training)
            self.assertFalse(np.array_equal(fit_values, expected_validation))
        expected_observed = _observed_probabilities(expected_validation, result["edges"])
        np.testing.assert_allclose(result["observed"], expected_observed)
        for model in DISTRIBUTION_ORDER:
            model_result = result["results"][model]
            if not model_result["optimizer"]["fit_valid"]:
                self.assertEqual(model_result["parameters"], {})
                self.assertTrue(np.isinf(model_result["rmse"]))
                self.assertIn("error", model_result)
                continue
            expected_probabilities = _model_bin_probabilities(
                model, model_result["parameters"], result["edges"]
            )
            expected_rmse = float(np.sqrt(np.mean(np.square(expected_observed - expected_probabilities))))
            self.assertAlmostEqual(model_result["rmse"], expected_rmse, places=14)
        self.assertEqual(result["training_count"], len(expected_training))
        self.assertEqual(result["validation_count"], len(expected_validation))

    def test_grouped_likelihood_rejects_zero_mass_only_for_observed_bins(self) -> None:
        invalid = _grouped_negative_log_likelihood(
            np.array([2.0, 0.0]), np.array([-np.inf, 0.0])
        )
        valid = _grouped_negative_log_likelihood(
            np.array([0.0, 2.0]), np.array([-np.inf, 0.0])
        )
        self.assertTrue(np.isinf(invalid))
        self.assertEqual(valid, 0.0)

    def test_optimizer_failure_is_checked_and_recorded(self) -> None:
        samples = generate_samples("normal", {"mu": 3.0, "sigma": 1.2}, 300, 204)
        edges = _bin_edges(samples)

        def optimizer_result(gradient):
            def minimize(objective, initial, **kwargs):
                return SimpleNamespace(
                    success=False,
                    status=1,
                    message="iteration limit reached",
                    x=np.asarray(initial),
                    fun=objective(np.asarray(initial)),
                    jac=np.full_like(initial, gradient, dtype=float),
                )
            return minimize

        with patch.object(identification.optimize, "minimize", side_effect=optimizer_result(0.0)):
            _, diagnostics = identification._fit_grouped_mle_with_diagnostics("normal", samples, edges)
        self.assertFalse(diagnostics["optimizer_success"])
        self.assertTrue(diagnostics["fit_valid"])
        self.assertEqual(diagnostics["acceptance"], "feasible_stationary_candidate")
        self.assertEqual(diagnostics["optimizer_message"], "iteration limit reached")

        with patch.object(identification.optimize, "minimize", side_effect=optimizer_result(1.0)):
            with self.assertRaises(identification._GroupedMLEFitError) as raised:
                fit_grouped_mle("normal", samples, edges)
        self.assertFalse(raised.exception.diagnostics["fit_valid"])
        self.assertIn("شرط ایستایی", raised.exception.diagnostics["rejection_reason"])

    def test_support_mismatch_invalidates_only_incompatible_models(self) -> None:
        samples = generate_samples("uniform", {"a": -5.0, "b": -2.0}, 300, 205)
        result = evaluate_samples(samples, seed=17)
        for model in ("exponential", "weibull"):
            with self.subTest(model=model):
                model_result = result["results"][model]
                self.assertTrue(np.isinf(model_result["rmse"]))
                self.assertFalse(model_result["optimizer"]["fit_valid"])
                self.assertIn("دستهٔ دارای مشاهده احتمال صفر دارد", model_result["error"])
        self.assertTrue(np.isfinite(result["results"]["uniform"]["rmse"]))

    def test_all_models_are_fitted_or_marked_invalid_and_rmse_selects_minimum(self) -> None:
        parameters = {
            "uniform": {"a": 1.0, "b": 5.0},
            "normal": {"mu": 4.0, "sigma": 1.0},
            "exponential": {"rate": 0.8},
            "poisson": {"rate": 4.0},
            "weibull": {"k": 1.6, "scale": 2.0},
        }
        for index, name in enumerate(DISTRIBUTION_ORDER):
            with self.subTest(distribution=name):
                samples = generate_samples(name, parameters[name], 600, 700 + index)
                result = evaluate_samples(samples)
                self.assertEqual(len(result["ranking"]), 5)
                self.assertEqual(
                    result["best"],
                    min(result["results"], key=lambda model: result["results"][model]["rmse"]),
                )
                for model in DISTRIBUTION_ORDER:
                    model_result = result["results"][model]
                    self.assertIn("fit_valid", model_result["optimizer"])
                    if model_result["optimizer"]["fit_valid"]:
                        self.assertTrue(model_result["parameters"])
                        self.assertTrue(np.isfinite(model_result["rmse"]))
                        probabilities = _model_bin_probabilities(
                            model, model_result["parameters"], result["edges"]
                        )
                        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=12)
                    else:
                        self.assertEqual(model_result["parameters"], {})
                        self.assertTrue(np.isinf(model_result["rmse"]))
                        self.assertIn("error", model_result)
                self.assertEqual(result["training_count"] + result["validation_count"], len(samples))

    def test_empirical_and_poisson_bin_probabilities_are_normalized(self) -> None:
        samples = generate_samples("poisson", {"rate": 3.5}, 400, 55)
        edges = _bin_edges(samples)
        observed = _observed_probabilities(samples, edges)
        expected = _model_bin_probabilities("poisson", {"rate": 3.5}, edges)
        self.assertAlmostEqual(float(observed.sum()), 1.0)
        self.assertAlmostEqual(float(expected.sum()), 1.0, places=12)
        result = evaluate_samples(samples)
        fitted = result["results"]["poisson"]
        fitted_probabilities = _model_bin_probabilities("poisson", fitted["parameters"], result["edges"])
        fitted_observed = _observed_probabilities(result["validation_samples"], result["edges"])
        calculated_rmse = float(np.sqrt(np.mean(np.square(fitted_observed - fitted_probabilities))))
        self.assertAlmostEqual(calculated_rmse, fitted["rmse"], places=14)
        self.assertEqual(
            result["best"],
            min(result["results"], key=lambda model: result["results"][model]["rmse"]),
        )

    def test_seed_reproducibility_and_random_source_families(self) -> None:
        first = run_random_experiment(500, 101)
        repeated = run_random_experiment(500, 101)
        changed = run_random_experiment(500, 102)
        self.assertEqual(first["truth"], repeated["truth"])
        np.testing.assert_array_equal(first["samples"], repeated["samples"])
        self.assertFalse(np.array_equal(first["samples"], changed["samples"]))
        generated_names = {random_generator_spec(seed)[0] for seed in range(50)}
        self.assertEqual(generated_names, set(DISTRIBUTION_ORDER))

    def test_sample_size_study_uses_required_sizes(self) -> None:
        study = run_sample_size_study("normal", {"mu": 4.5, "sigma": 0.8}, 88)
        self.assertEqual(
            [row["sample_count"] for row in study],
            list(BENCHMARK_SAMPLE_SIZES),
        )
        self.assertTrue(all(row["best"] in DISTRIBUTION_ORDER for row in study))

    def test_default_benchmark_configuration_has_30_experiments(self) -> None:
        self.assertEqual(BENCHMARK_SAMPLE_SIZES, (500, 2000))
        self.assertEqual(len(DISTRIBUTION_ORDER) * len(BENCHMARK_SEEDS) * len(BENCHMARK_SAMPLE_SIZES), 30)

    def test_benchmark_covers_each_source_family_and_seed(self) -> None:
        rows = benchmark_identification(seeds=(13, 37), sample_sizes=(500, 1000))
        self.assertEqual(len(rows), 20)
        self.assertEqual({row["truth"] for row in rows}, set(DISTRIBUTION_ORDER))
        self.assertTrue(all(isinstance(row["correct"], bool) for row in rows))
        expected_fields = {
            "truth", "seed", "sample_count", "generation_seed", "split_seed",
            "best", "correct", "results",
        }
        self.assertTrue(all(set(row) == expected_fields for row in rows))
        self.assertTrue(all(row["generation_seed"] == row["seed"] + row["sample_count"] for row in rows))
        self.assertTrue(all(row["split_seed"] == row["seed"] for row in rows))

    def test_poisson_seed23_sample500_abnormal_termination_is_accepted_when_valid(self) -> None:
        samples = generate_samples("poisson", {"rate": 7.0}, 500, 523)
        training, validation = _split_samples(samples, 0.2, 23)
        edges = _bin_edges(training)

        parameters, diagnostics = identification._fit_grouped_mle_with_diagnostics(
            "poisson", training, edges
        )

        self.assertTrue(diagnostics["fit_valid"])
        self.assertAlmostEqual(parameters["rate"], 6.7875, delta=1e-7)
        self.assertTrue(np.isfinite(diagnostics["objective"]))

        result = evaluate_samples(samples, seed=23)
        poisson = result["results"]["poisson"]
        self.assertTrue(poisson["optimizer"]["fit_valid"])
        self.assertEqual(result["best"], "poisson")
        self.assertAlmostEqual(poisson["rmse"], 0.012955601, places=8)


if __name__ == "__main__":
    unittest.main()
