"""Small known-parameter checks, distinct from the empirical GPR bootstrap."""

import numpy as np
from scipy.special import expit

from estimate import fit
from model import evaluate, simulate, unpack
from validate import OUT, fixture, reference, write

SEED = 162600
TRAIN = 6000
SIZE = 6800


def execute():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, attempts = [], []
    for student in (False, True):
        truth = fixture(student)
        x = np.ones((SIZE, 1))
        for replicate in range(3):
            seed = SEED + 1000 * student + 5 * replicate
            y, hidden = simulate(x, truth, student, seed)
            yr, sr = simulate(x, truth, student, seed)
            assert np.array_equal(y, yr) and np.array_equal(hidden, sr)
            true_ll, _, true_path = evaluate(y, x, truth, student, keep=True)
            replay = reference(y, x, truth, student)
            assert np.max(np.abs(replay[:, :7] - true_path)) < 2e-9
            result = fit(
                y[:TRAIN],
                x[:TRAIN],
                "MG0",
                student,
                seed + 3,
                [("true_start", truth)],
                n_starts=4,
            )
            key = dict(
                family="T" if student else "G",
                replicate=replicate,
                seed=seed,
                train_n=TRAIN,
                evaluation_n=SIZE - TRAIN,
                valid_starts=result["valid_count"],
                attempts=result["attempted"],
            )
            attempts.extend(dict(**key, **a) for a in result["attempts"])
            if result["best"] is None:
                rows.append(dict(**key, status="no_valid_optimum"))
                continue
            theta = np.array(result["best"]["theta"])
            _, _, path = evaluate(y, x, theta, student, keep=True)
            parameters = unpack(theta, 1)
            p_actual = expit(truth[:2])
            p_estimated = expit(theta[:2])
            rows.append(
                dict(
                    **key,
                    status="valid_density_fit",
                    true_p01=p_actual[0],
                    estimated_p01=p_estimated[0],
                    true_p11=p_actual[1],
                    estimated_p11=p_estimated[1],
                    true_df=7 if student else np.inf,
                    estimated_df=2 + np.exp(theta[-1]) if student else np.inf,
                    estimated_low_sd=np.sqrt(parameters[1][0]),
                    estimated_high_sd=np.sqrt(parameters[1][1]),
                    true_low_sd=np.sqrt(1.3),
                    true_high_sd=np.sqrt(9.2),
                    true_low_mean=truth[2],
                    true_high_mean=truth[6],
                    estimated_low_mean=parameters[0][0],
                    estimated_high_mean=parameters[0][1],
                    fit_training_ll=result["best"]["llf"],
                    true_training_ll=true_path[:TRAIN, 4].sum(),
                    fit_validation_nll=-path[TRAIN:, 4].mean(),
                    true_validation_nll=-true_path[TRAIN:, 4].mean(),
                    classification_accuracy=np.mean(
                        (path[TRAIN:, 1] > 0.5) == hidden[TRAIN:]
                    ),
                    true_path_error=np.max(np.abs(replay[:, :7] - true_path)),
                    bound=result["best"]["boundary"],
                )
            )
    write("known_parameter_recovery", rows)
    write("known_parameter_attempts", attempts)
    print("Known-parameter recovery experiment saved.", flush=True)


if __name__ == "__main__":
    execute()
