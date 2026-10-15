from benchmarks.simulate import default_config, run_masking_test


def demonstrate_robustness():
    """
    Runs staged detector diagnostics on a synthetic crowded field with gradients.
    """
    print("==================================================")
    print("  WEIGHTMASK CROWDED-FIELD SIMULATION EXAMPLE")
    print("==================================================")

    # Configuration: Extremely crowded field with background gradients
    class Args:
        size = 1024
        noise = 15.0
        stars = 500  # Very crowded
        streak = 40.0
        mask_pct = 0.0
        regime_type = "complex"

    print(f"Goal: Detect artifacts in a field with {Args.stars} stars and Poisson noise.")

    # Run masking test
    metrics = run_masking_test(default_config(), Args, save_fits=True)

    print("\nRobustness Metrics Summary:")
    for name, val in metrics.items():
        if not isinstance(val, (tuple, list)) or len(val) < 2:
            print(f"  {name:12} | {val}")
            continue
        p, r = val
        print(f"  {name:12} | Precision: {p:.3f} | Recall: {r:.3f}")

    print("\nVisual artifacts produced in 'test_outputs/':")
    print("  - mask_streak.fits: Shows the high-SNR satellite trail detection.")
    print("  - mask_obj.fits: Shows the deblended object mask.")
    print("  - mask_sat.fits: Shows saturated cores and grew bleed trails.")


if __name__ == "__main__":
    demonstrate_robustness()
