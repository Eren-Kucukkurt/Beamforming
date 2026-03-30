from .main_persistent import run_persistent_models

if __name__ == "__main__":
    print("Starting persistent user-normalized simulation sequence...")
    run_persistent_models(("UMa", "RMa"))
    print("Simulation complete. Check the 'plots' directory for PNG files.")
