# When Popularity Moves — demo (Group 1)

Runs on any laptop, no GPU or training needed (all recommendations are precomputed from our seed-0 models).

    pip install -r requirements.txt
    streamlit run app.py

The browser opens at http://localhost:8501.

Tabs
1. Popularity moves: drift of the popularity direction over time, and the top items in any period.
2. Compare recommendations: one user, four recommenders side by side (MF, DDC, TRP, C-TRP), with hits (✓),
   head/tail type and each item's popularity trend. Users are ordered with the clearest examples first.
3. Results: the main table and the accuracy-vs-head-share figure.

Data: data/*.json.gz is produced by demo/build_data.py in the project code.
