# GGRD-SP Roadmap

## Energy Grid Adaptation (2027-01-02 | `6d1632a`)
- **Issue**: Stage 1 builds per-(recipe, region) canonical binding-energy grids from the loaded dataset's scan-bound intersection. This canonical binding-energy may not be the same as the binding energy range of new/unseen production data.
  - **Possible solution:** Drop out-of-range production data when its energy range is larger than the training energy range. Extrapolate production data when its energy range is narrower than the training energy range.
  - **Acceptance Criteria:** Trained model accept unseen production data (unknown energy grid) measured by known recipe and no impact on model performance.
