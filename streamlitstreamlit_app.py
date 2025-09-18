# streamlit_app.py
# Streamlit 대시보드 앱 (한국어 UI)
# - 공개 데이터(국제 + 한국) 대시보드
# - 사용자 입력(보고서 계획표 기반의 요약/시각화) 대시보드
#
# 주요 공개 데이터 출처 (코드 주석에 명시)
# NOAA / Climate.gov global mean sea level: https://www.climate.gov/maps-data/dataset/global-mean-sea-level-graph
# NASA sea level / PO.DAAC / JPL summaries: https://sealevel.nasa.gov/, https://podaac.jpl.nasa.gov/
# CSIRO / BOM summaries (호주 주변/위성): https://www.csiro.au/, https://www.bom.gov.au/pacific/projects/pslm/
# AVISO / Copernicus sea level indicators: https://climate.copernicus.eu/, https://www.aviso.altimetry.fr/
# 대한민국(해양수산부/국립해양조사원) 해수면 통계 및 공공데이터: https://coast.mof.go.kr/, https://www.data.go.kr/data/15146025/fileData.do
#
# 구현 규칙 요약:
# - 전처리 표준: date, value, group(optional)
# - @st.cache_data 사용
# - 미래 날짜(앱 실행일 기준 로컬 자정 이후)는 제거 (현재 앱 기준일은 시스템 시간 사용)
# - API 실패 시 재시도 후 예시 데이터로 대체, 사용자에게 한국어 안내 표시
# - Pretendard 폰트 시도: /fonts/Pretendard-Bold.ttf (없으면 건너뜀)
#
# 유의: 앱은 인터넷에서 공개 데이터(위 URL)를 시도하여 불러옵니다. 네트워크 실패 시 예시 데이터로 자동 대체됩니다.

import io
import time
import math
import requests
from datetime import datetime, date, timedelta
from functools import wraps

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ---------- 설정 ----------
st.set_page_config(page_title="해수면 상승 대시보드 (공개데이터 + 보고서 기반 사용자대시보드)",
                   layout="wide")

TODAY = pd.to_datetime(datetime.now().date())  # 로컬 시스템 날짜 자정 기준 (앱 실행일자)
MAX_DATE = TODAY  # 오늘(로컬 자정) 이후 데이터 제거

# Pretendard 폰트 적용 시도 (있으면 적용)
PRETENDARD_PATH = "/fonts/Pretendard-Bold.ttf"
try:
    with open(PRETENDARD_PATH, "rb"):
        st.markdown(
            f"""
            <style>
            @font-face {{
                font-family: 'PretendardCustom';
                src: url('{PRETENDARD_PATH}');
            }}
            html, body, [class*="css"]  {{
                font-family: PretendardCustom, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans KR", "Apple SD Gothic Neo", "Malgun Gothic", "맑은 고딕", sans-serif;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )
except Exception:
    # 파일이 없으면 무시 (자동 생략 규칙)
    pass

# ---------- 유틸: 재시도 데코레이터 ----------
def retry(times=3, delay=1.0):
    def deco(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for i in range(times):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exc = e
                    time.sleep(delay)
            raise last_exc
        return wrapper
    return deco

# ---------- 데이터 로드 (공개 데이터) ----------
@st.cache_data(ttl=3600)
def load_global_sea_level():
    """
    전 세계 평균 해수면(연/월) 데이터를 시도해서 불러옵니다.
    1) 공식 소스 시도 (DataHub / NOAA / NASA 등)
    2) 실패 시 예시(내장) 데이터 반환 및 사용자 안내를 위해 flag 포함
    """
    # 시도할 공개 데이터 URL 목록 (여러 출처 중 우선순위로 시도)
    urls = [
        # DataHub 'Global Average Absolute Sea Level Change, 1880-2014' (예시)
        "https://datahub.io/core/sea-level-rise/r/sea-level.csv",
        # NOAA/Climate.gov aggregate (웹에서 그래프 데이터 직접 제공하는 경우가 있어 2차 시도)
        "https://www.climate.gov/sites/default/files/Global_mean_sea_level_1880-2013.csv",
        # NASA: 제공하는 CSV가 없다면 이 시도는 실패할 수 있음; 예비
        "https://sealevel.nasa.gov/system/resources/files/2576_SeaLevel_GMSL_1880-2023.csv"
    ]
    last_err = None
    for url in urls:
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            # 공통 전처리: 찾을 수 있는 date 컬럼을 date로 변환
            # 여러 출처의 컬럼명이 다를 수 있어 탄력적으로 처리
            if "Year" in df.columns:
                df = df.rename(columns={"Year":"year"})
                if 'CSIRO_adjusted_GMSL' in df.columns:
                    # datahub 형식
                    df['date'] = pd.to_datetime(df['year'].astype(int), format='%Y')
                    df['value'] = df['CSIRO_adjusted_GMSL']
                else:
                    # 연도만 있는 경우
                    df['date'] = pd.to_datetime(df['year'].astype(int), format='%Y')
                    # 시도: 찾아 쓸만한 수치 컬럼
                    val_cols = [c for c in df.columns if c.lower().startswith('gmsl') or 'sea' in c.lower() or 'level' in c.lower()]
                    if val_cols:
                        df['value'] = df[val_cols[0]]
                    else:
                        df['value'] = df.iloc[:,1]
            elif 'date' in df.columns or 'Date' in df.columns:
                if 'date' not in df.columns:
                    df = df.rename(columns={c: 'date' for c in df.columns if c.lower()=='date' or c.lower()=='datetime'})
                df['date'] = pd.to_datetime(df['date'])
                # value 찾기
                val_cols = [c for c in df.columns if c.lower() in ['value','gmsl','sea_level','absolute_sea_level','level']]
                if val_cols:
                    df['value'] = df[val_cols[0]]
                else:
                    # fallback: 두번째 열
                    df['value'] = df.iloc[:,1]
            else:
                # fallback: 첫 두 칼럼 사용
                df.columns = ['year','value'] + list(df.columns[2:])
                df['date'] = pd.to_datetime(df['year'].astype(int), format='%Y')
            # 표준화: date, value
            df = df[['date','value']].dropna().copy()
            # 제거: 미래 날짜 (오늘 이후)
            df = df[df['date'] <= MAX_DATE]
            df = df.sort_values('date').reset_index(drop=True)
            return df, {"source": url, "fetched": True}
        except Exception as e:
            last_err = e
            continue

    # 모두 실패 -> 예시(내장) 데이터 생성
    # 예시: 1880~2024 연평균 누적 변화 (단순 선형 + 가속)
    years = np.arange(1880, int(TODAY.year)+1)
    # 누적: 대략 0에서 0.25 m까지 증가 가정 (임의 예시)
    cum = np.cumsum(np.linspace(0.0, 0.0045, len(years))) * 100  # cm scale pseudo
    df_example = pd.DataFrame({"date": pd.to_datetime(years, format='%Y'), "value": cum})
    return df_example, {"source": "내장 예시 데이터 (공개 소스 불가)", "fetched": False, "error": str(last_err)}

@st.cache_data(ttl=3600)
def load_korea_coastal_data():
    """
    국립해양조사원 / 공공데이터포털의 '해수면 월간/주간 전망 통계'를 시도해 불러옵니다.
    실패 시 Input 섹션(보고서 요약)에 기반한 예시 시계열을 생성합니다.
    """
    # data.go.kr 파일 링크 (메타 페이지). 실제 파일 링크는 변경될 수 있으므로 먼저 메타 페이지 요청 후 파싱이 필요.
    # 여기서는 바로 CSV 파일 링크 시도(예비)
    candidate_urls = [
        "https://data.go.kr/download/15017303/fileData.do",  # 예시 (사이트 구조에 따라 실패 가능)
    ]
    last_err = None
    for url in candidate_urls:
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            # 표준화: date, value
            # 가정: 'yyyy-mm' 또는 'date' 컬럼 포함
            if 'date' not in df.columns:
                possible = [c for c in df.columns if 'year' in c.lower() or 'ym' in c.lower() or 'month' in c.lower()]
                if possible:
                    df = df.rename(columns={possible[0]:'date'})
            df['date'] = pd.to_datetime(df['date'])
            # 해수면 높이 컬럼명 탐색
            val_cols = [c for c in df.columns if 'sea' in c.lower() or '수면' in c or 'm'==c.lower() or 'height' in c.lower()]
            if val_cols:
                df['value'] = df[val_cols[0]]
            else:
                df['value'] = df.iloc[:,1]
            df = df[['date','value']].dropna()
            df = df[df['date'] <= MAX_DATE]
            return df.sort_values('date').reset_index(drop=True), {"source": url, "fetched": True}
        except Exception as e:
            last_err = e
            continue

    # 실패 -> 보고서 입력(Input) 기반 예시 생성 (1991~2023, 연 단위)
    # 보고서 내용: 1991~2020 기간 평균 9.1cm 증가 (연 평균 3.03mm는 보고서 다른 부분)
    years = np.arange(1991, int(TODAY.year)+1)
    # 기본선: 누적 0에서 10.7 cm (1989~2023 라는 보도도 존재하므로 약간 상이한 수치)
    # create smooth increasing series with acceleration after 2010 per report
    values = []
    for y in years:
        if y < 2001:
            inc = 0.00380  # 1991~2000 연 3.80mm -> m
        elif y < 2011:
            inc = 0.00013  # 2001~2010 연 0.13mm (reported odd small)
        else:
            inc = 0.00427  # 2011~2020 연 4.27mm
        values.append(inc)
    cum = np.cumsum(values) * 1000  # mm -> mm; convert to mm then to cm below
    # convert mm to cm
    cum_cm = cum / 10.0
    df_example = pd.DataFrame({"date": pd.to_datetime(years, format='%Y'), "value": cum_cm})
    return df_example, {"source": "내장 예시(보고서 기반 대한민국 연안 데이터)", "fetched": False, "error": str(last_err)}

# ---------- 공개 데이터 로드 시도 ----------
st.title("🌊 해수면 상승 대시보드 — 공개 데이터 + 보고서 기반 사용자대시보드")
st.markdown("**(왼쪽 메뉴)** 공개데이터 대시보드와 보고서 계획표 기반 사용자 대시보드를 차례로 제공합니다. 모든 라벨은 한국어입니다.")

with st.spinner("공개 데이터(국제·대한민국) 불러오는 중..."):
    try:
        global_df, global_meta = load_global_sea_level()
    except Exception as e:
        global_df = pd.DataFrame({"date": pd.to_datetime([1900, 1950, 2000]), "value":[0.0, 50.0, 100.0]})
        global_meta = {"source":"내장 예시 - 실패시 대체", "fetched": False, "error": str(e)}
    try:
        korea_df, korea_meta = load_korea_coastal_data()
    except Exception as e:
        korea_df = pd.DataFrame({"date": pd.to_datetime([1991,2000,2010,2020]), "value":[0.0,3.5,6.0,9.1]})
        korea_meta = {"source":"내장 예시 - 실패시 대체", "fetched": False, "error": str(e)}

# 공개 데이터 섹션
st.header("공개 데이터 분석 (국제 · 대한민국)")
col1, col2 = st.columns([2,1])

with col1:
    st.subheader("전세계 평균 해수면 변화 (연 단위)")
    st.caption(f"데이터 출처 시도: {global_meta.get('source')}")
    # Plot: 연도별 누적(또는 value가 변화량이면 누적표시)
    try:
        fig_g = px.line(global_df, x="date", y="value", title="전세계 평균 해수면 변화", labels={"date":"연도", "value":"값(원본 단위)"},
                        template="plotly_white")
        fig_g.update_layout(legend_title_text=None)
        st.plotly_chart(fig_g, use_container_width=True)
    except Exception as e:
        st.error("전세계 데이터 시각화 중 오류가 발생했습니다.")
        st.write(global_df.head())

    st.markdown("**데이터 다운로드 (전처리된 표)**")
    csv_g = global_df.to_csv(index=False).encode('utf-8')
    st.download_button("🔽 전세계 해수면 데이터 CSV 다운로드", data=csv_g, file_name="global_sea_level.csv", mime="text/csv")

with col2:
    st.subheader("우리나라 연안 해수면 변화(연 단위 요약)")
    st.caption(f"데이터 출처 시도: {korea_meta.get('source')}")
    try:
        fig_k = px.line(korea_df, x="date", y="value", markers=True,
                        title="대한민국 연안 해수면 변화 (예시/관측 기준)",
                        labels={"date":"연도", "value":"해수면 누적 변화 (cm)"}, template="plotly_white")
        st.plotly_chart(fig_k, use_container_width=True)
    except Exception as e:
        st.write(korea_df.head())

    st.markdown("**데이터 다운로드 (대한민국 전처리 표)**")
    csv_k = korea_df.to_csv(index=False).encode('utf-8')
    st.download_button("🔽 대한민국 연안 해수면 데이터 CSV 다운로드", data=csv_k, file_name="korea_sea_level.csv", mime="text/csv")

# 세계 지도 / 지역 지도 섹션 (간단한 마커 맵)
st.subheader("전세계 해수면 영향 지도 (요약)")
st.markdown("해당 맵은 공개 데이터 중 고해상도 격자 자료에 기반한 정교한 지도를 바로 불러오기 어려운 경우 예시/요약 표현을 사용합니다. 자세한 격자/위성 자료는 NASA / AVISO / Copernicus 원문을 참고하세요.")
# 간단한 국가별 예시 데이터 (공개 소스 요약값 기반, 실제 분석시 원본 격자 자료를 연결 권장)
map_df = pd.DataFrame({
    "country": ["대한민국","오스트레일리아","미국","몰디브","방글라데시"],
    "lat":[36.5,-25.0,37.1,3.2,23.7],
    "lon":[127.5,133.0,-95.7,73.5,90.4],
    "sea_level_trend_mm_per_year":[3.06,4.0,3.3,6.5,5.0]
})
try:
    fig_map = px.scatter_mapbox(map_df, lat="lat", lon="lon", size="sea_level_trend_mm_per_year",
                                hover_name="country", hover_data=["sea_level_trend_mm_per_year"],
                                title="국가별(요약) 해수면 상승률(mm/yr) — 예시",
                                mapbox_style="carto-positron", zoom=1)
    st.plotly_chart(fig_map, use_container_width=True)
except Exception:
    st.write(map_df)

st.markdown("---")

# ---------- 사용자 입력(보고서 계획표 기반) 대시보드 ----------
st.header("사용자 입력 기반 대시보드 (보고서 계획표를 코드 내 데이터로 변환하여 시각화)")
st.markdown("이 섹션은 질문에 제공된 보고서 계획표(문장·수치)를 바탕으로 자동 생성된 데이터와 시각화입니다. 앱 실행 중 파일 업로드나 추가 입력을 요구하지 않습니다.")

# --- 사용자 입력 데이터(보고서 텍스트 기반)로 생성한 표들 ---
# 1) 대한민국: '지난 20년간 기온에 따른 해수면 상승 변화' -> 합성 시계열 (2005-2024)
years = np.arange(max(2005, int(TODAY.year)-19), int(TODAY.year)+1)
# 합성 기온 변화 (deg C anomaly) - 단순 예시
np.random.seed(42)
temp_anom = np.linspace(0.2, 1.0, len(years)) + np.random.normal(0, 0.05, len(years))
# 해수면 누적 변화 (cm) - 기온 영향 + 가속
sea_cm = np.cumsum( (temp_anom - temp_anom.mean())*0.8 + 0.3 )  # 단위 예시 cm scale
user_timeseries = pd.DataFrame({"date": pd.to_datetime(years, format='%Y'), "기온이상(℃)": temp_anom, "해수면_누적(cm)": sea_cm})

# 2) 청소년 설문: 불안감 비율 (입력에 있는 수치 사용)
survey = pd.DataFrame({
    "항목":["기후위기 불안(매우 그렇다)","기후위기 불안(그렇다)","불안감 없음"],
    "비율":[24.8,51.5,23.7]
})
# 연령대 분포
age_dist = pd.DataFrame({"연령대":["만 5~12세","만 13~18세"], "비율":[63.4,36.6]})

# 3) 청소년 미래 직업/인식 막대그래프 - 예시 합성 (보고서 문장 기반)
jobs = pd.DataFrame({
    "영향인식":["높음","보통","낮음"],
    "비율":[55,30,15]
})

# 사용자 대시보드: 시각화 및 사이드바 옵션 자동 구성
st.subheader("1) 지난 20년간 기온과 해수면(예시 시계열)")
st.caption("데이터: 보고서 계획표 기반 합성 데이터 (앱 내 생성)")
# sidebar controls for smoothing / range
with st.sidebar.expander("시계열 옵션 (사용자 입력 대시보드)"):
    smoothing = st.checkbox("이동평균 스무딩 적용 (3년)", value=True)
    show_temp = st.checkbox("기온 이상 표시", value=True)
    show_sea = st.checkbox("해수면 표시", value=True)

ts = user_timeseries.copy()
if smoothing:
    ts["기온이상(℃)_스무딩"] = ts["기온이상(℃)"].rolling(3, center=True, min_periods=1).mean()
    ts["해수면_누적(cm)_스무딩"] = ts["해수면_누적(cm)"].rolling(3, center=True, min_periods=1).mean()

fig_ts = px.line()
if show_temp:
    ytemp = "기온이상(℃)_스무딩" if smoothing else "기온이상(℃)"
    fig_ts.add_scatter(x=ts['date'], y=ts[ytemp], mode='lines+markers', name='기온 이상 (℃)')
if show_sea:
    ysea = "해수면_누적(cm)_스무딩" if smoothing else "해수면_누적(cm)"
    fig_ts.add_scatter(x=ts['date'], y=ts[ysea], mode='lines+markers', name='해수면 누적 (cm)', yaxis="y2")

fig_ts.update_layout(
    title="(보고서 기반) 지난 20년 기온 이상 vs 해수면 누적 변화 (예시)",
    xaxis_title="연도",
    yaxis=dict(title="기온 이상 (℃)"),
    yaxis2=dict(title="해수면 누적 (cm)", overlaying="y", side="right"),
    legend_title_text=None,
    template="plotly_white"
)
st.plotly_chart(fig_ts, use_container_width=True)

# download
st.download_button("🔽 시계열(보고서 기반) CSV 다운로드", data=ts.to_csv(index=False).encode('utf-8'), file_name="user_timeseries_report.csv", mime="text/csv")

st.markdown("---")
# 설문 시각화
st.subheader("2) 청소년 대상 기후불안 설문 요약")
col_a, col_b = st.columns(2)
with col_a:
    st.markdown("### 설문: 불안감 응답 비율")
    fig_pie = px.pie(survey, names='항목', values='비율', title="기후위기로 인한 불안감 응답 비율(예시)")
    st.plotly_chart(fig_pie, use_container_width=True)
with col_b:
    st.markdown("### 설문: 연령대 분포")
    fig_age = px.bar(age_dist, x='연령대', y='비율', title="조사 대상 연령대 분포(예시)", labels={"연령대":"연령대","비율":"비율(%)"})
    st.plotly_chart(fig_age, use_container_width=True)

st.markdown("설문 데이터 다운로드")
st.download_button("🔽 설문 데이터 CSV 다운로드", data=survey.to_csv(index=False).encode('utf-8'), file_name="survey_summary.csv", mime="text/csv")

st.markdown("---")
st.subheader("3) 청소년 미래 직업에 대한 기후위기 인식 (예시)")
st.caption("보고서 텍스트에서 도출한 핵심 메시지 시각화 (합성 데이터)")
fig_jobs = px.bar(jobs, x='영향인식', y='비율', labels={'영향인식':'인식','비율':'비율(%)'},
                  title="청소년의 기후위기 영향 인식 (예시)")
st.plotly_chart(fig_jobs, use_container_width=True)
st.download_button("🔽 직업·인식 데이터 CSV 다운로드", data=jobs.to_csv(index=False).encode('utf-8'), file_name="youth_jobs_opinion.csv", mime="text/csv")

st.markdown("---")

# 정책 제언 / 보고서용 텍스트 출력 (보고서 본문 초안 생성 지원)
st.header("보고서 본문 초안 (요약)")
st.markdown("""
**제목(가제)**: 🌊🏫 내일은 물 위의 학교? : 🚨 해수면 상승의 경고  
**서론 요약**  
최근 관측 자료와 위성 데이터는 전 지구적 해수면 상승과 가속화를 분명히 보여줍니다. 우리나라 연안 역시 지난 수십 년 동안 유의미한 상승을 기록하였고(예: 1991~2020 약 9.1cm), 이는 청소년의 주거·안전·정신건강에 심각한 영향을 미칠 수 있습니다.

**본론 요약 (데이터 기반)**  
1. 전세계 평균 해수면은 1880년 이후 지속 상승했으며, 특히 1993년 이후 위성 관측에서 상승률이 가속화되었습니다. (NOAA, NASA, CSIRO, Copernicus 등 관측/분석 자료)  
2. 우리나라 연안 관측에서도 최근 수십 년간 상승이 확인되었고, 지역별·연안 구간별 차이가 존재합니다. (국립해양조사원/해양수산부 발표)  
3. 설문 결과(보고서 기반 예시) : 저소득층 포함 청소년 대다수가 기후위기로 인한 불안감을 느낌.

**결론 및 제언(요약)**  
- 교육기관·정부·지역사회는 청소년 대상 심리지원과 기후교육을 강화해야 합니다.  
- 장기적으로는 해안 보호 인프라, 식량 안정성 정책, 기후 취약계층 안전망 확충이 필요합니다.
""")

# 하단: 원본 데이터/자료 링크 표시 (사용자가 원문 확인 가능하도록)
st.markdown("---")
st.markdown("### 참고(원본) 자료(예시 링크) — 원문 확인 권장")
st.markdown("""
- NOAA / Climate.gov — Global mean sea level 자료: https://www.climate.gov/maps-data/dataset/global-mean-sea-level-graph  
- NASA Sea Level / PO.DAAC / JPL — 해수면 변화 분석: https://sealevel.nasa.gov/  
- CSIRO / Bureau of Meteorology (호주 해역/위성 관측): https://www.csiro.au/ , https://www.bom.gov.au/  
- AVISO / Copernicus 해수면 지표: https://www.aviso.altimetry.fr/ , https://climate.copernicus.eu/  
- 대한민국(해양수산부 / 국립해양조사원) 연안 해수면 통계 및 공공데이터: https://coast.mof.go.kr/ , https://www.data.go.kr/
""")

st.info("참고: 앱은 먼저 공식 공개 데이터를 불러오려 시도합니다. 네트워크 또는 출처 변경으로 원문 CSV를 직접 불러오지 못하면 보고서 입력에 기반한 예시(내장) 데이터로 자동 대체됩니다. (대체 여부는 각 그래프의 출처 캡션에 표시됩니다.)")
