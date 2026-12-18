"""Match MovieLens-1M titles to TMDB movies and store their poster paths in docs/display/data/ml1m/tmdb.json
(read by the RecLab "Recommendation display" page; the committed file is an empty placeholder until this is run).

The key never enters the repository or the website: it is read from the environment, used only here (offline),
and the website only gets TMDB ids and poster paths. Posters are loaded by the browser from TMDB's image server.

  Your TMDB "API Read Access Token" (themoviedb.org -> Settings -> API; the long token, not the short API key):
    PowerShell:  $env:TMDB_READ_TOKEN = '<token>'
  then:
    python pipeline/tmdb.py [--handoff PATH]

Matching (ML-1M has titles like "Usual Suspects, The (1995)" but no TMDB ids): search TMDB for the title with the
article moved to the front, restricted to the release year; if nothing is found, the year +-1, then the alternative
title in parentheses, then no year. Responses are cached in pipeline/cache/tmdb_cache.json (not committed), and every
match is listed in pipeline/cache/tmdb_matches.csv for checking by hand.
"""
import argparse, concurrent.futures as cf, difflib, json, os, re, sys, time, unicodedata, urllib.error, urllib.parse, urllib.request
import pandas as pd
import common as C

API = 'https://api.themoviedb.org/3/search/movie'
CACHE = os.path.join(C.REPO, 'pipeline', 'cache', 'tmdb_cache.json')
ARTICLES = ('The', 'A', 'An', 'Les', 'La', 'Le', 'L\'', 'Il', 'Das', 'Der', 'Die', 'El', 'Los', 'Las', 'Det', 'Den')


def front(t):
    """'Usual Suspects, The' -> 'The Usual Suspects'"""
    for a in ARTICLES:
        suf = ', ' + a
        if t.endswith(suf):
            return (a + ('' if a.endswith("'") else ' ') + t[:-len(suf)]).strip()
    return t


def parse(title):
    m = re.match(r'^(.*)\s\((\d{4})\)\s*$', title)
    name, year = (m.group(1), int(m.group(2))) if m else (title, None)
    alt = None
    m2 = re.match(r'^(.*?)\s\((.+)\)$', name)                 # 'City of Lost Children, The (Cité des enfants perdus, La)'
    if m2:
        name, alt = m2.group(1), m2.group(2)
        alt = None if alt.lower().startswith('a.k.a.') else front(alt)
    return front(name), alt, year


class Client:
    def __init__(self, token):
        # the long "API Read Access Token" (a JWT, starts with eyJ) goes in the header; the short v3 "API Key" in the URL
        self.h = {'accept': 'application/json'}
        self.auth = {}
        if token.startswith('eyJ'):
            self.h['Authorization'] = f'Bearer {token}'
        else:
            self.auth = {'api_key': token}
        self.cache = json.load(open(CACHE, encoding='utf-8')) if os.path.exists(CACHE) else {}

    def search(self, q, year=None):
        key = f'{q}|{year}'
        if key in self.cache:
            return self.cache[key]
        params = {'query': q, 'include_adult': 'false', 'language': 'en-US', 'page': 1}
        if year:
            params['primary_release_year'] = year
        url = API + '?' + urllib.parse.urlencode({**params, **self.auth})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=self.h), timeout=20) as r:
                    res = json.load(r)['results'][:5]
                break
            except urllib.error.HTTPError as e:
                e.close()                                   # an unclosed error response keeps its socket open
                if e.code == 401:
                    sys.exit('TMDB refused the token (401). Use the "API Read Access Token" from themoviedb.org -> Settings -> API.')
                if e.code == 429 or e.code >= 500:
                    wait = float(e.headers.get('Retry-After') or 0) or 1 + attempt
                    print(f'  TMDB {e.code}, retrying in {wait:.0f}s', file=sys.stderr, flush=True)
                    time.sleep(wait); continue
                raise
            except (urllib.error.URLError, OSError) as e:      # includes timeouts
                print(f'  network error ({e}), retrying', file=sys.stderr, flush=True)
                time.sleep(1 + attempt)
        else:
            raise RuntimeError(f'TMDB search failed: {q!r}')
        res = [{'id': x['id'], 'title': x.get('title'), 'date': x.get('release_date') or '', 'poster': x.get('poster_path')}
               for x in res]
        self.cache[key] = res
        return res

    def save(self):
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        snap = dict(self.cache)                            # workers keep adding while this writes
        with open(CACHE, 'w', encoding='utf-8') as f:
            json.dump(snap, f, ensure_ascii=False)


def norm(t):
    """'Prêt-à-Porter' -> 'pretaporter', '8½' -> '812': letters and digits only, accents dropped"""
    t = unicodedata.normalize('NFKD', str(t)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]', '', t)


def fits(q, r):
    """how well a TMDB title r fits the query q (0..1); TMDB's search also returns loosely related titles
    ('Seven' -> 'Seven Sundays', making-of shorts), so a result is only used when its title really matches"""
    a, b = norm(q), norm(r)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(b) >= 6 and b in a:                                  # 'Star Wars' for 'Star Wars: Episode IV - A New Hope'
        return 0.9
    if str(r).lower().startswith(str(q).lower() + ':'):        # 'My Left Foot: The Story of Christy Brown'
        return 0.9
    m = re.match(r"^(.+?)(?:'s|:)\s+(.+)$", str(r))             # "National Lampoon's Vacation", 'Martin Lawrence: You So Crazy'
    if m and norm(m.group(2)) == a and 'making of' not in str(r).lower():
        return 0.9
    return difflib.SequenceMatcher(None, a, b).ratio()


FIT = 0.85


def match(cl, title):
    name, alt, year = parse(title)
    tries = []
    if year:
        tries += [(name, year, 'title+year'), (name, year - 1, 'title+year-1'), (name, year + 1, 'title+year+1')]
        if alt:
            tries += [(alt, year, 'alt+year')]
    tries += [(name, None, 'title only')] + ([(alt, None, 'alt only')] if alt else [])
    for q, y, how in tries:
        res = cl.search(q, y)
        scored = [(max(fits(name, r['title']), fits(alt, r['title']) if alt else 0), bool(r['poster']), -k, r) for k, r in enumerate(res)]
        scored = [x for x in scored if x[0] >= FIT]
        if scored:
            best = max(scored, key=lambda x: x[:3])[3]               # best title fit, then has a poster, then TMDB's order
            return {'tmdb': best['id'], 'poster': best['poster'], 'tmdb_title': best['title'], 'tmdb_date': best['date'],
                    'how': how, 'query': q}
    return {'tmdb': None, 'poster': None, 'tmdb_title': None, 'tmdb_date': None, 'how': 'not found', 'query': name}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--handoff', default=None); a = ap.parse_args()
    token = os.environ.get('TMDB_READ_TOKEN', '').strip()
    if not token:
        sys.exit('Set TMDB_READ_TOKEN first (the "API Read Access Token" or the "API Key" from themoviedb.org -> Settings -> API).')
    C.setup(a.handoff)
    tt = pd.read_csv(os.path.join(C.ROOT, 'data', 'ml1m_item_titles.csv'))
    cl = Client(token)
    try:                                                    # check the key once before starting 3,000+ searches
        with urllib.request.urlopen(urllib.request.Request('https://api.themoviedb.org/3/configuration?' + urllib.parse.urlencode(cl.auth), headers=cl.h), timeout=20):
            pass
    except urllib.error.HTTPError as e:
        e.close()
        sys.exit(f'TMDB refused the key ({e.code}). Use the "API Read Access Token" or the "API Key" from themoviedb.org -> Settings -> API.')
    print('TMDB key accepted', flush=True)
    rows = [None] * len(tt); t0 = time.time()
    print(f'matching {len(tt)} titles with TMDB (progress every 100; responses are cached, so a rerun resumes)', flush=True)
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(match, cl, t): k for k, t in enumerate(tt.title)}
        for n, f in enumerate(cf.as_completed(futs), 1):
            rows[futs[f]] = f.result()
            if n % 100 == 0:
                print(f'  {n}/{len(tt)}  {time.time() - t0:.0f}s', flush=True); cl.save()
    cl.save()
    df = pd.concat([tt, pd.DataFrame(rows)], axis=1)
    df.to_csv(os.path.join(C.REPO, 'pipeline', 'cache', 'tmdb_matches.csv'), index=False, encoding='utf-8-sig')
    out = {'source': 'The Movie Database (TMDB) search API, matched by title and release year (pipeline/tmdb.py)',
           'image_base': 'https://image.tmdb.org/t/p/',
           'items': {int(i): [int(r['tmdb']), r['poster']] for i, r in zip(tt.item, rows) if r['tmdb'] is not None}}
    json.dump(out, open(os.path.join(C.OUT, '..', 'display', 'data', 'ml1m', 'tmdb.json'), 'w', encoding='utf-8'), separators=(',', ':'))
    print(f'{len(df)} titles: {df.tmdb.notna().sum()} matched, {df.poster.notna().sum()} with a poster, '
          f'{(df.how == "not found").sum()} not found')
    print(df.how.value_counts().to_string())
    print('wrote docs/display/data/ml1m/tmdb.json and pipeline/cache/tmdb_matches.csv')


if __name__ == '__main__':
    main()
