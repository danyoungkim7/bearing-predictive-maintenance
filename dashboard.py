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
    return '규칙을 만들 때 쓴 데이터' if b['used_for_rule'] else '규칙을 만들 때 쓰지 않은 데이터'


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
    fig = go.Figure(go.Scatter(x=d['age_min'], y=d['ratio'], mode='lines', line=dict(color=BLUE, width=2),
                               hovertemplate='%{x:.1f}분 · %{y:.2f}배<extra></extra>'))
    r = d[d['decision'] == 'replace']
    fig.add_scatter(x=r['age_min'], y=r['ratio'], mode='markers', marker=dict(color=RED, size=5),
                    hovertemplate='%{x:.1f}분 · %{y:.2f}배 · 교체<extra></extra>')
    fig.add_hline(y=limit, line=dict(color=INK, dash='dash', width=1.2))
    fig.add_annotation(x=0.01, xref='paper', y=math.log10(limit), yanchor='bottom', showarrow=False, text=f'기준 {limit:.2f}배')
    style(fig, 330)
    fig.update_yaxes(type='log', title='30회 전 대비 (배)', tickvals=[1, 1.5, 2, 3, 5, 10, 30, 100, 300, 1000])
    fig.update_xaxes(title='가동 시간 (분)')
    return fig


def band_chart(bands):
    names = list(bands)
    color = [RED if v > rule['threshold_ratio'] else BLUE for v in bands.values()]
    fig = go.Figure(go.Bar(x=list(bands.values()), y=[band_name(n) for n in names], orientation='h', marker_color=color,
                           hovertemplate='%{y} · %{x:.2f}배<extra></extra>'))
    fig.add_vline(x=rule['threshold_ratio'], line=dict(color=INK, dash='dash', width=1.2))
    style(fig, 430)
    fig.update_yaxes(autorange='reversed', showgrid=False, tickfont=dict(size=11))
    fig.update_xaxes(title='30회 전 대비 (배)', rangemode='tozero')
    return fig


def answer_card(last, info):
    if last['status'] == 'warming_up':
        st.html(f'<div class="answer" style="--c:{GRAY}"><div class="big">정상 기준 모으는 중 '
                f'{last["index"] + 1}/{rule["baseline_end"]}</div><div class="why">이 설비의 평소 진동을 먼저 익힌 뒤 판단합니다.</div></div>')
        return
    name, color = ANSWER[last['decision']]
    ago = rule_lag_min(info)
    side = '넘었습니다' if last['decision'] == 'replace' else '넘지 않았습니다'
    todo = '10분 뒤 정비를 기다리지 말고 지금 교체' if last['decision'] == 'replace' else '10분 뒤 정비까지 미룸'
    st.html(f'<div class="answer" style="--c:{color}"><div class="big"><span>{name}</span></div><div class="why">{todo}. '
            f'가장 많이 커진 진동은 {band_name(last["band"])} 대역으로 {ago:g}분 전의 {last["ratio"]:.2f}배이고, '
            f'기준 {rule["threshold_ratio"]:.2f}배를 {side}.</div></div>')


def rule_lag_min(info):
    return round(30 * info['interval_min'], 1)


def hindsight(df, info):
    """기록이 끝난 뒤에만 알 수 있는 결과. 판단에는 쓰지 않는다."""
    end = df['age_min'].iloc[-1]
    late = df[(df['age_min'] >= end - rule['horizon_min'] - 1e-9) & df['decision'].notna()]
    if late.empty:
        return
    n = int((late['decision'] == 'postpone').sum())
    st.info(f'**기록 종료 후 확인** · 마지막 {rule["horizon_min"]}분의 판단 {len(late)}번 중 {len(late) - n}번은 교체, '
            f'{n}번은 미룸이었습니다. 이 결과는 기록이 끝난 뒤에만 알 수 있고 판단에는 쓰지 않습니다.')


def page_decision():
    with st.sidebar:
        ids = list(bearings)
        pick = st.selectbox('설비', ids, index=ids.index(s.bearing or ('XJTU2_1' if 'XJTU2_1' in ids else ids[0])),
                            format_func=lambda i: f'{i} · {bearings[i]["dataset"]}')
        speed = st.select_slider('한 번에 재생할 측정 수', [1, 10, 25, 50, 100], value=25)
        if s.bearing != pick:
            start(pick)
        if st.button('일시정지' if s.running else '재생', type='primary', width='stretch', disabled=s.finished):
            s.running = not s.running
            st.rerun()
        one = st.button('측정 하나만 진행', width='stretch', disabled=s.running or s.finished)
        if st.button('처음부터', width='stretch'):
            start(pick)
    info = bearings[pick]
    st.title('10분 뒤 정비까지 미뤄도 되는가')
    st.warning(rule['notice'], icon='⚠️')
    st.caption(f'{pick} · {info["condition"]} · 측정 간격 {info["interval_min"] * 60:.0f}초 · 입력: {info["input"]} · **{role(info)}**')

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
            st.info('왼쪽의 재생을 누르면 과거 기록을 처음부터 다시 흘려보냅니다.')
            return
        df, last = pd.DataFrame(s.rows), s.rows[-1]
        answer_card(last, info)
        decided = df[df['decision'].notna()]
        c = st.columns(4)
        c[0].metric('가동 시간', f'{last["age_min"]:.1f}분')
        c[1].metric('재생한 측정', f'{len(df):,} / {info["measurements"]:,}')
        c[2].metric('지금까지 미룬 비율', f'{(decided["decision"] == "postpone").mean():.0%}' if len(decided) else '-')
        c[3].metric('판단이 바뀐 횟수', f'{int((decided["decision"] != decided["decision"].shift()).sum() - 1)}번' if len(decided) else '-')
        if s.finished:
            hindsight(df, info)
        if not len(decided):
            return
        left, right = st.columns([3, 2])
        with left:
            st.subheader('가장 많이 커진 대역의 증가')
            st.caption('빨간 점은 교체로 판단한 측정')
            st.plotly_chart(history_chart(df), width='stretch', key='history')
        with right:
            st.subheader('지금 16개 대역')
            st.caption('빨간 막대는 기준을 넘은 대역')
            st.plotly_chart(band_chart(last['bands']), width='stretch', key='bands')
        with st.expander('최근 판단 20개'):
            t = decided.tail(20)[['index', 'age_min', 'decision', 'ratio', 'band']].iloc[::-1]
            t['decision'] = t['decision'].map(lambda d: ANSWER[d][0])
            t['band'] = t['band'].map(band_name)
            st.dataframe(t.rename(columns={'index': '측정 번호', 'age_min': '가동 시간(분)', 'decision': '판단',
                                           'ratio': '증가(배)', 'band': '가장 커진 대역'}).round(2), hide_index=True, width='stretch')

    s.stepped = False
    live()


# ----------------------------------------------------------------------------- 2. 계산 일치 점검
def stage_table(report):
    t = pd.DataFrame(report['stages'])
    first = report['first_bad_stage']
    t['결과'] = ['✓ 같음' if not n else ('▲ 여기서 처음 달라짐' if name == first else '▲ 앞 단계 영향')
               for name, n in zip(t['stage'], t['mismatched'])]
    t['max_diff'] = t['max_diff'].map(lambda v: '0' if v == 0 else f'{v:.1e}')
    t['first_index'] = t['first_index'].map(lambda v: '-' if pd.isna(v) else f'{int(v)}번째')
    st.dataframe(t[['label', 'compared', 'mismatched', 'max_diff', 'first_index', '결과']].rename(columns={
        'label': '계산 단계', 'compared': '비교한 측정', 'mismatched': '다른 측정', 'max_diff': '최대 차이',
        'first_index': '처음 달라진 측정'}), hide_index=True, width='stretch')


def page_parity():
    st.title('배치와 실시간이 같은 답을 내는가')
    st.write('재생하면서 저장한 단계별 값을, 같은 기록을 처음부터 다시 읽어 한 번에 계산한 값과 비교합니다.')
    if not s.rows:
        st.info('설비 판단 화면에서 먼저 기록을 재생해 주세요.')
    else:
        st.subheader(f'{s.bearing} · 측정 {len(s.rows):,}개')
        c1, c2 = st.columns([2, 3], vertical_alignment='bottom')
        fault = c2.selectbox('모의 오류를 넣을 단계 (점검 기능 확인용)', [None] + list(STAGE_NAMES),
                             format_func=lambda x: STAGE_NAMES[x] if x else '넣지 않음')
        if c1.button('비교하기', type='primary', disabled=s.running, width='stretch'):
            with st.spinner('기록을 처음부터 다시 계산하는 중'):
                s.parity = call('POST', f'/sessions/{s.session}/parity', params={'fault': fault} if fault else {})
        if s.parity:
            p = s.parity
            if p['simulated_fault']:
                st.warning(f'모의 오류입니다. {STAGE_NAMES[p["simulated_fault"]]} 단계에 1조분의 1 크기의 차이를 일부러 넣었습니다.')
            if p['match']:
                st.success(f'모든 단계의 값이 완전히 같습니다. 판단 {p["decisions"]:,}개 중 다른 것 0개.')
            else:
                st.error(f'**{p["first_bad_label"]}** 단계에서 처음 달라졌습니다. 판단 {p["decisions"]:,}개 중 다른 것 {p["decision_mismatched"]}개.')
            stage_table(p)
    st.divider()
    st.subheader('이 점검을 만든 이유: 예전 시스템의 불일치 (재현)')
    try:
        old = call('GET', '/results/legacy_skew')
    except httpx.HTTPError:
        st.caption('재현 결과 파일이 없습니다.')
        return
    was = old['original_run']
    st.write(f'예전 잔여수명 예측 시스템은 같은 진동을 넣어도 배치와 실시간의 답이 달랐습니다. 발견했을 때는 예측 '
             f'{was["predictions"]}개 중 **{was["mismatched"]}개**, 최대 **{was["max_diff_sec"]}초** 차이였습니다. '
             f'같은 모델로 다시 만들어 보면 {old["system"]}에서는 {old["mismatched"]}개, 최대 {old["max_diff_sec"]:.1f}초입니다.')
    t = pd.DataFrame([{'예전 모델의 입력': k, '다른 값': v['mismatched_values'], '최대 차이': '0' if not v['max_diff'] else f'{v["max_diff"]:.1e}'}
                      for k, v in old['inputs'].items()])
    st.dataframe(t, hide_index=True, width='stretch')
    st.write('이동평균만 달랐습니다. 배치는 pandas, 실시간은 NumPy로 따로 계산하고 있었습니다. '
             '그래서 새 시스템은 두 경로가 같은 계산 함수를 쓰고, 단계마다 값을 남겨 비교합니다.')


# ----------------------------------------------------------------------------- 3. 검증 결과
def page_results():
    st.title('이 판단을 얼마나 믿을 수 있는가')
    st.warning(rule['notice'], icon='⚠️')
    try:
        r = call('GET', '/results/check_summary')
    except httpx.HTTPError:
        st.info('결과 파일이 없습니다. python -m scripts.decision_system_check 를 실행해 주세요.')
        return
    f, x = r['FEMTO-ST'], r['XJTU-SY']
    st.dataframe(pd.DataFrame([
        {'데이터': f'XJTU-SY {x["bearings"]}개 (외부 검증)', '정비 연기율': f'{x["postponed"]:.0%}', '미룬 뒤 10분 안에 고장': f'{x["risk"]:.1%}',
         '항상 미룰 때 고장': f'{x["always_postpone_risk"]:.1%}', '해석': '위험은 줄었지만 연기율이 목표 50%에 못 미침'},
        {'데이터': f'FEMTO-ST {f["bearings"]}개 (규칙을 만든 데이터)', '정비 연기율': f'{f["postponed"]:.0%}', '미룬 뒤 10분 안에 고장': f'{f["risk"]:.1%}',
         '항상 미룰 때 고장': f'{f["always_postpone_risk"]:.1%}', '해석': '규칙을 맞춘 데이터라 성능으로 보면 안 됨'}]), hide_index=True, width='stretch')
    st.caption('베어링마다 같은 비중으로 평균한 값입니다. 정상 기준 110회를 모을 수 없는 짧은 XJTU-SY 2개는 뺐습니다.')
    st.subheader('시스템이 연구 때와 같은 답을 내는가')
    c = st.columns(3)
    c[0].metric('비교한 판단', f'{r["decisions"]:,}개')
    c[1].metric('배치와 실시간이 다른 판단', f'{r["parity_decision_mismatched"]}개')
    c[2].metric('연구 코드와 다른 판단', f'{r["research_decision_mismatched"]}개')
    n = r['research_mismatched_without_tolerance']
    if n:
        st.write(f'허용 오차 없이 비교하면 연구 코드와 {n}개가 달랐습니다. 임계값이 실제 측정 하나의 점수와 똑같아서, 소수점 16번째 자리의 차이로 '
                 '미룸과 교체가 갈린 것입니다. 임계값은 그대로 두고 10억분의 1 이내는 같은 값으로 보도록 고쳤습니다.')


st.navigation([st.Page(page_decision, title='설비 판단', url_path='decision', default=True),
               st.Page(page_parity, title='계산 일치 점검', url_path='parity'),
               st.Page(page_results, title='검증 결과', url_path='results')]).run()
