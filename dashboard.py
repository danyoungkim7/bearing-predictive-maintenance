"""정비 판단 화면. 실행: python -m streamlit run dashboard.py"""
import math
import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API = os.environ.get('API_URL', 'http://127.0.0.1:8000')
BLUE, RED, GREEN, GRAY, INK, GRID = '#2a78d6', '#dc3c3d', '#006c10', '#898781', '#0b0b0b', '#e7e7e7'
ANSWER = {'postpone': ('✓ 미룸', GREEN), 'replace': ('▲ 교체', RED)}
HEADLINE = {'postpone': '✓ 10분 뒤 정비까지 미룸', 'replace': '▲ 지금 교체'}
AXIS = {'h': '수평', 'v': '수직'}
STAGE_NAMES = {'features': 'FFT 특징', 'log_energy': '대역 에너지(로그)', 'level': '정상 대비', 'smooth': '이동 중앙값',
               'growth': '30회 전 대비 증가량', 'score': '점수'}

st.set_page_config(page_title='베어링 정비 판단', page_icon='⚙️', layout='wide')
st.html("""<style>
.block-container {padding-top: 3.2rem; max-width: 1280px}
.answer {border: 1px solid #e1e0d9; border-left: 8px solid var(--c); border-radius: 8px; padding: 18px 24px; background: #fff}
.answer .big {font-size: 2.5rem; font-weight: 700; line-height: 1.25; color: #0b0b0b}
.answer .big span {color: var(--c)}
.answer .why {font-size: 1.05rem; color: #3b3a37; margin-top: 4px}
</style>""")


def call(method, path, **kw):
    r = httpx.request(method, API + path, timeout=180, **kw)
    r.raise_for_status()
    return r.json()


try:
    rule, bearings = call('GET', '/rule'), {b['id']: b for b in call('GET', '/bearings')['bearings']}
except httpx.HTTPError:
    st.error('판단 서버에 연결할 수 없습니다. 먼저 API 서버를 켜 주세요.')
    st.stop()
if not bearings:
    st.error('재생할 데이터가 없습니다. README의 데이터 준비를 확인해 주세요.')
    st.stop()

s = st.session_state
for k, v in {'session': None, 'bearing': None, 'rows': [], 'running': False, 'finished': False, 'parity': None}.items():
    s.setdefault(k, v)


def band_name(band):
    axis, k = band.split('_band')
    return f'{AXIS[axis]} {int(k) * 1600:,}~{(int(k) + 1) * 1600:,}Hz'


def role(b):
    return '규칙 설정에 쓴 데이터' if b['used_for_rule'] else '외부 검증 데이터'


def start(bearing):
    if s.session:
        httpx.delete(f'{API}/sessions/{s.session}', timeout=60)
    s.session = call('POST', '/sessions', json={'bearing_id': bearing})['session_id']
    s.bearing, s.rows, s.running, s.finished, s.parity = bearing, [], False, False, None


def advance(count):
    r = call('POST', f'/sessions/{s.session}/step', params={'count': count})
    s.rows += r['measurements']
    s.finished, s.parity = r['finished'], None
    if s.finished:
        s.running = False


def style(fig, height, **axes):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor='#fff', paper_bgcolor='#fff',
                      font=dict(color=INK, size=13), showlegend=False, hovermode='closest', bargap=0.25, **axes)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# ----------------------------------------------------------------------------- 1. 설비 판단
def history_chart(df):
    d = df[df['ratio'].notna()]
    limit = rule['threshold_ratio']
    fig = go.Figure(go.Scatter(x=d['age_min'], y=d['ratio'], mode='lines', line=dict(color=BLUE, width=2), showlegend=False,
                               hovertemplate='%{x:.1f}분 · %{y:.2f}배<extra></extra>'))
    r = d[d['decision'] == 'replace']
    fig.add_scatter(x=r['age_min'], y=r['ratio'], mode='markers', name='교체 판단', marker=dict(color=RED, size=5),
                    hovertemplate='%{x:.1f}분 · %{y:.2f}배 · 교체<extra></extra>')
    fig.add_hline(y=limit, line=dict(color=INK, dash='dash', width=1.2))
    fig.add_annotation(x=0.01, xref='paper', y=math.log10(limit), yanchor='bottom', showarrow=False, text=f'기준 {limit:.2f}배')
    style(fig, 430)
    fig.update_layout(showlegend=True, legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.8)'))
    fig.update_yaxes(type='log', title='30회 전 대비 (배)', tickvals=[1, 1.5, 2, 3, 5, 10, 30, 100, 300, 1000])
    fig.update_xaxes(title='가동 시간 (분)')
    return fig


def band_chart(bands):
    names = list(bands)
    color = [RED if v > rule['threshold_ratio'] else BLUE for v in bands.values()]
    fig = go.Figure(go.Bar(x=list(bands.values()), y=[band_name(n) for n in names], orientation='h', marker_color=color,
                           hovertemplate='%{y} · %{x:.2f}배<extra></extra>'))
    fig.add_vline(x=rule['threshold_ratio'], line=dict(color=INK, dash='dash', width=1.2))
    fig.add_annotation(x=rule['threshold_ratio'], y=1, yref='paper', yanchor='bottom', showarrow=False, text='기준')
    style(fig, 430)
    fig.update_layout(margin_t=26)
    fig.update_yaxes(autorange='reversed', showgrid=False, tickfont=dict(size=11))
    fig.update_xaxes(title='30회 전 대비 (배)', rangemode='tozero')
    return fig


def answer_card(last, info):
    if last['status'] == 'warming_up':
        st.html(f'<div class="answer" style="--c:{GRAY}"><div class="big">정상 기준 수집 중 '
                f'{last["index"] + 1}/{rule["baseline_end"]}</div><div class="why">{rule["baseline_end"]}회 측정 후 판단 시작</div></div>')
        return
    name, color = HEADLINE[last['decision']], ANSWER[last['decision']][1]
    ago = rule_lag_min(info)
    st.html(f'<div class="answer" style="--c:{color}"><div class="big"><span>{name}</span></div><div class="why">{band_name(last["band"])} 진동이 '
            f'{ago:g}분 전의 {last["ratio"]:.2f}배 (기준 {rule["threshold_ratio"]:.2f}배)</div></div>')


def rule_lag_min(info):
    return round(30 * info['interval_min'], 1)


def hindsight(df, info):
    """기록이 끝난 뒤에만 알 수 있는 결과. 판단에는 쓰지 않는다."""
    end = df['age_min'].iloc[-1]
    late = df[(df['age_min'] >= end - rule['horizon_min'] - 1e-9) & df['decision'].notna()]
    if late.empty:
        return
    n = int((late['decision'] == 'postpone').sum())
    st.info(f'기록 종료. 마지막 {rule["horizon_min"]}분 판단 {len(late)}회 중 교체 {len(late) - n}회, 미룸 {n}회')


def page_decision():
    with st.sidebar:
        ids = list(bearings)
        pick = st.selectbox('설비', ids, index=ids.index(s.bearing or ('XJTU2_1' if 'XJTU2_1' in ids else ids[0])),
                            format_func=lambda i: f'{i} ({bearings[i]["dataset"]})')
        speed = st.select_slider('재생 속도 (초당 측정 수)', [1, 10, 25, 50, 100], value=25)
        if s.bearing != pick:
            start(pick)
        if st.button('일시정지' if s.running else '재생', type='primary', width='stretch', disabled=s.finished):
            s.running = not s.running
            st.rerun()
        one = st.button('1회 진행', width='stretch', disabled=s.running or s.finished)
        if st.button('처음부터', width='stretch'):
            start(pick)
    info = bearings[pick]
    st.title('정비 판단')
    st.warning(rule['notice'])
    st.caption(f'{role(info)}, {info["condition"]}, {info["interval_min"] * 60:.0f}초 간격 측정')

    @st.fragment(run_every=1.0 if s.running else None)
    def live():
        if one and not s.running and not s.get('stepped'):
            s.stepped = True
            advance(1)
        elif s.running:
            advance(speed)
            if s.finished:
                st.rerun()
        if not s.rows:
            st.info('재생을 누르면 시작합니다.')
            return
        df, last = pd.DataFrame(s.rows), s.rows[-1]
        answer_card(last, info)
        decided = df[df['decision'].notna()]
        c = st.columns(4)
        c[0].metric('가동 시간', f'{last["age_min"]:.1f}분')
        c[1].metric('측정', f'{len(df):,} / {info["measurements"]:,}')
        c[2].metric('미룸 비율', f'{(decided["decision"] == "postpone").mean():.0%}' if len(decided) else '-')
        c[3].metric('판단 변경', f'{int((decided["decision"] != decided["decision"].shift()).sum() - 1)}회' if len(decided) else '-')
        if s.finished:
            hindsight(df, info)
        if not len(decided):
            return
        left, right = st.columns([3, 2])
        with left:
            st.subheader('최대 증가 대역 추이')
            st.plotly_chart(history_chart(df), width='stretch', key='history')
        with right:
            st.subheader('대역별 증가')
            st.plotly_chart(band_chart(last['bands']), width='stretch', key='bands')
        with st.expander('최근 판단 20개'):
            t = decided.tail(20)[['index', 'age_min', 'decision', 'ratio', 'band']].iloc[::-1]
            t['decision'] = t['decision'].map(lambda d: ANSWER[d][0])
            t['band'] = t['band'].map(band_name)
            st.dataframe(t.rename(columns={'index': '측정 번호', 'age_min': '가동 시간(분)', 'decision': '판단',
                                           'ratio': '증가(배)', 'band': '최대 증가 대역'}).round(2), hide_index=True, width='stretch')

    s.stepped = False
    live()


# ----------------------------------------------------------------------------- 2. 배치·실시간 비교
def stage_table(report):
    t = pd.DataFrame(report['stages'])
    first = report['first_bad_stage']
    t['결과'] = ['✓ 일치' if not n else ('▲ 첫 불일치' if name == first else '▲ 앞 단계 영향')
               for name, n in zip(t['stage'], t['mismatched'])]
    t['max_diff'] = t['max_diff'].map(lambda v: '0' if v == 0 else f'{v:.1e}')
    t['first_index'] = t['first_index'].map(lambda v: '-' if pd.isna(v) else f'{int(v)}번째')
    st.dataframe(t[['label', 'compared', 'mismatched', 'max_diff', 'first_index', '결과']].rename(columns={
        'label': '단계', 'compared': '비교한 측정', 'mismatched': '불일치', 'max_diff': '최대 차이',
        'first_index': '불일치 시작'}), hide_index=True, width='stretch')


def page_parity():
    st.title('배치·실시간 비교')
    if not s.rows:
        st.info('정비 판단에서 기록을 먼저 재생해 주세요.')
    else:
        st.subheader(f'{s.bearing} 측정 {len(s.rows):,}개')
        c1, c2 = st.columns([2, 3], vertical_alignment='bottom')
        fault = c2.selectbox('테스트용 오류', [None] + list(STAGE_NAMES),
                             format_func=lambda x: STAGE_NAMES[x] if x else '없음')
        if c1.button('비교', type='primary', disabled=s.running, width='stretch'):
            with st.spinner('계산 중'):
                s.parity = call('POST', f'/sessions/{s.session}/parity', params={'fault': fault} if fault else {})
        if s.parity:
            p = s.parity
            if p['simulated_fault']:
                st.warning(f'테스트용 오류를 넣은 결과입니다. ({STAGE_NAMES[p["simulated_fault"]]} × (1 + 1e-12))')
            if p['match']:
                st.success(f'판단 {p["decisions"]:,}개 모두 일치')
            else:
                st.error(f'{p["first_bad_label"]} 단계부터 값이 다름 (판단이 바뀐 측정 {p["decision_mismatched"]}개)')
            stage_table(p)
    st.divider()
    st.subheader('예전 시스템 불일치 재현')
    try:
        old = call('GET', '/results/legacy_skew')
    except httpx.HTTPError:
        st.caption('재현 결과 파일이 없습니다.')
        return
    was = old['original_run']
    st.caption('10회 이동평균을 배치는 pandas, 실시간은 NumPy로 계산해 생긴 차이')
    st.dataframe(pd.DataFrame([{'': n, '불일치': f'{v["mismatched"]} / {v["predictions"]}개', '최대 차이': f'{v["max_diff_sec"]:.1f}초'}
                               for n, v in ((f'발견 당시 ({was["system"]})', was), (f'재현 ({old["system"]})', old))]),
                 hide_index=True, width='stretch')
    t = pd.DataFrame([{'모델 입력': k, '불일치': v['mismatched_values'], '최대 차이': '0' if not v['max_diff'] else f'{v["max_diff"]:.1e}'}
                      for k, v in old['inputs'].items()])
    st.dataframe(t, hide_index=True, width='stretch')


# ----------------------------------------------------------------------------- 3. 검증 결과
def page_results():
    st.title('검증 결과')
    try:
        r = call('GET', '/results/check_summary')
    except httpx.HTTPError:
        st.info('결과 파일이 없습니다. python -m scripts.decision_system_check 를 실행해 주세요.')
        return
    f, x = r['FEMTO-ST'], r['XJTU-SY']
    st.dataframe(pd.DataFrame([
        {'데이터': f'XJTU-SY {x["bearings"]}개', '정비 연기율': f'{x["postponed"]:.0%}', '미룸 후 10분 내 고장': f'{x["risk"]:.1%}',
         '항상 미룰 때 고장': f'{x["always_postpone_risk"]:.1%}', '비고': '외부 검증, 연기율 목표 50% 미달'},
        {'데이터': f'FEMTO-ST {f["bearings"]}개', '정비 연기율': f'{f["postponed"]:.0%}', '미룸 후 10분 내 고장': f'{f["risk"]:.1%}',
         '항상 미룰 때 고장': f'{f["always_postpone_risk"]:.1%}', '비고': '규칙 설정에 쓴 데이터'}]), hide_index=True, width='stretch')
    st.subheader('판단 비교')
    c = st.columns(3)
    c[0].metric('전체 판단', f'{r["decisions"]:,}개')
    c[1].metric('배치·실시간 불일치', f'{r["parity_decision_mismatched"]}개')
    c[2].metric('연구 코드와 불일치', f'{r["research_decision_mismatched"]}개')


st.navigation([st.Page(page_decision, title='정비 판단', url_path='decision', default=True),
               st.Page(page_parity, title='배치·실시간 비교', url_path='parity'),
               st.Page(page_results, title='검증 결과', url_path='results')]).run()
