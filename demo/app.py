"""When Popularity Moves — Group 1 demo (NYCU Big Data Analytics, Fall 2026).
run:  pip install -r requirements.txt  &&  streamlit run app.py"""
import gzip, json, os
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title='When Popularity Moves · Group 1', layout='wide')

METHODS = {'MF': 'Matrix factorization (no debiasing)', 'DDC': 'DDC, KDD 2026 (static geometric debiasing)',
           'TRP': 'TRP (ours): recency prior', 'C-TRP': 'C-TRP (ours): recency prior + per-user calibration'}
DS = {'Douban (9 years, strong drift)': 'douban', 'MovieLens-1M (3 years, with titles)': 'ml1m'}


@st.cache_data
def load(name):
    with gzip.open(os.path.join(HERE, 'data', f'{name}.json.gz'), 'rt') as f:
        return json.load(f)


st.title('When Popularity Moves')
st.caption('Does popularity debiasing still work when popularity drifts over time?  ·  Group 1, NYCU Big Data Analytics')
ds_label = st.sidebar.radio('Dataset', list(DS))
D = load(DS[ds_label]); items = D['items']; periods = D['periods']
st.sidebar.markdown('---')
st.sidebar.markdown('**Head item** = top 20% items by all-time popularity.\n\n'
                    '**Trend** = the item\'s share of all interactions in each period (‰), oldest → test period.')

tab1, tab2, tab3 = st.tabs(['① Popularity moves', '② Compare recommendations', '③ Results'])

# ---------------------------------------------------------------- 1. drift
with tab1:
    st.subheader('What is popular changes over time')
    st.write('Static debiasing (DDC) learns **one** popularity direction from all training data. '
             'If the popular items change, that direction is out of date by test time.')
    c1, c2 = st.columns([3, 2])
    with c1:
        h = pd.DataFrame(D['h1']).set_index('start')
        h = h.rename(columns={'cos_to_global': 'direction similarity',
                              'spearman_proj_vs_windowpop': 'ranking power',
                              'head20_jaccard_vs_T1': 'top-item overlap'})
        st.caption('direction similarity = cosine(window e_pop, global e_pop) · ranking power = Spearman(global e_pop, '
                   'this window\'s popularity) · top-item overlap = Jaccard of top-20% items with the first window')
        st.line_chart(h.drop(columns=['window']), height=320)
    with c2:
        if DS[ds_label] == 'douban':
            st.metric('Ranking power of the global direction', '0.84 → 0.54')
            st.metric('Top-20% items shared across windows', '22 %')
        else:
            st.metric('Cosine to the global direction', '≥ 0.97')
            st.write('MovieLens covers only 3 years, so the direction barely moves, but the hit movies still change '
                     '(see the table below).')
    st.markdown('#### Top 10 items in a chosen period')
    p = st.select_slider('Period', options=list(range(len(periods))), value=len(periods) - 1, format_func=lambda i: periods[i])
    rows = [{'#': r + 1, 'item': items[str(i)]['t'], 'head (all-time)': '●' if items[str(i)]['h'] else '',
             f'share in first period (‰)': items[str(i)]['tr'][0], f'share now (‰)': items[str(i)]['tr'][p],
             'trend': items[str(i)]['tr']} for r, i in enumerate(D['top_by_window'][p])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={'trend': st.column_config.LineChartColumn('trend over time', width='medium')})

# ---------------------------------------------------------------- 2. compare
with tab2:
    st.subheader('Same user, four recommenders')
    def gain(u):
        t = set(u['truth']); c = u['lists']['C-TRP|1.0']
        tail_hits = sum(i in t and not items[str(i)]['h'] for i in c)
        return (tail_hits, sum(i in t for i in c) - sum(i in t for i in u['lists']['MF']))
    users = sorted(D['users'], key=gain, reverse=True)
    c1, c2 = st.columns([2, 3])
    with c1:
        ui = st.selectbox('User', range(len(users)), format_func=lambda j: f"user {users[j]['id']}  ·  {len(users[j]['truth'])} items in the test period")
    with c2:
        rho = st.select_slider('C-TRP calibration strength ρ  (0 = plain TRP, 1 = match the user\'s own head share)',
                               options=[0.25, 0.5, 1.0], value=1.0)
    U = users[ui]; truth = set(U['truth'])
    st.write(f"This user's past interactions are **{U['hu']:.0%} head items**.  "
             f"Across all test users, {D['head_truth']:.0%} of what people actually watch next is head.  "
             '✓ = the user really interacted with the item in the test period.')
    with st.expander('Recently watched (most recent first)'):
        st.write(', '.join(items[str(i)]['t'] for i in U['recent']))
    grid = st.columns(2) + st.columns(2)
    for col, m in zip(grid, METHODS):
        rec = U['lists'][m if m != 'C-TRP' else f'C-TRP|{rho}']
        hits = sum(i in truth for i in rec); hs = sum(items[str(i)]['h'] for i in rec) / len(rec)
        with col:
            st.markdown(f'**{m}**  \n<span style="font-size:0.8em;color:gray">{METHODS[m]}</span>', unsafe_allow_html=True)
            a, b, c = st.columns(3)
            a.metric('hits in top-20', hits); b.metric('head share', f'{hs:.0%}')
            c.metric('tail hits', sum(i in truth and not items[str(i)]['h'] for i in rec))
            df = pd.DataFrame([{'': '✓' if i in truth else '', 'item': items[str(i)]['t'],
                                'type': 'head' if items[str(i)]['h'] else 'tail', 'trend': items[str(i)]['tr']} for i in rec])
            st.dataframe(df, hide_index=True, height=736, use_container_width=True,
                         column_config={'trend': st.column_config.LineChartColumn('popularity trend', width='medium', y_min=0),
                                        '': st.column_config.TextColumn('hit', width='small'),
                                        'type': st.column_config.TextColumn('type', width='small')})
    st.info('What to look for: MF and DDC recommend items that **were** popular (falling trends). '
            'TRP recommends what is popular **now** (rising trends) but only head items. '
            'C-TRP keeps the timely items and adds tail items up to the user\'s own taste.')

# ---------------------------------------------------------------- 3. results
with tab3:
    st.subheader('Results (chronological split, MF backbone, mean of 3 seeds)')
    res = {
        'douban': [('MF', .0267, .0003, .99), ('DDC', .0263, .0006, .98), ('PDA (SIGIR 2021)', .0598, .0000, 1.00),
                   ('TRP (ours)', .0595, .0000, 1.00), ('C-TRP ρ=0.5 (ours)', .0581, .0088, .87),
                   ('C-TRP ρ=1 (ours)', .0564, .0159, .75), ('MF + calibration ρ=1', .0248, .0080, .75)],
        'ml1m': [('MF', .2612, .0023, .97), ('DDC', .2609, .0013, .99), ('PDA (SIGIR 2021)', .2758, .0001, 1.00),
                 ('TRP (ours)', .2727, .0000, 1.00), ('C-TRP ρ=0.25 (ours)', .2721, .0168, .91),
                 ('C-TRP ρ=1 (ours)', .2541, .0379, .66), ('MF + calibration ρ=1', .2409, .0267, .66)]}[DS[ds_label]]
    df = pd.DataFrame(res, columns=['method', 'NDCG@20 (accuracy)', 'TailRecall@20 (finds tail items)', 'head share in top-20'])
    df['NDCG vs MF'] = [f'{100 * (x / res[0][1] - 1):+.0f}%' for x in df['NDCG@20 (accuracy)']]
    st.dataframe(df, hide_index=True, use_container_width=True, column_config={
        'NDCG@20 (accuracy)': st.column_config.NumberColumn(format='%.4f'),
        'TailRecall@20 (finds tail items)': st.column_config.NumberColumn(format='%.4f'),
        'head share in top-20': st.column_config.NumberColumn(format='%.2f')})
    st.markdown('**DDC on its own dataset (Tmall, MRR@10, 1 seed):** random split +11.9 % (paper +13 %), '
                'chronological split **−19.8 %** (same code, same data; only the split changed).')
    img = os.path.join(HERE, 'tradeoff.png')
    if os.path.exists(img):
        st.image(img, caption='Accuracy vs. head share: C-TRP (orange) stays above calibration alone (grey) at every level.')
