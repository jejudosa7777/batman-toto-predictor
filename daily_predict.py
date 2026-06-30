"""
매일 5시 — 베트맨 당일 월드컵 경기 예측 + 결과 반환
출력: 텔레그램용 포맷 문자열 (stdout 마지막 블록)
"""
import sys, os, re, asyncio, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from dotenv import load_dotenv
load_dotenv()

from playwright.async_api import async_playwright
from scrapers.polymarket import PolymarketScraper
from analysis.feature_engineering import FeatureEngineer
from analysis.jinx_encoder import JinxEncoder
from models.predictor import EnsemblePredictor
from models.transformer_predictor import TransformerPredictor
from datetime import datetime

WORKDIR = os.path.dirname(__file__)

TEAM_MAP = {
    '퀴라소':'Curaçao','쿠라사오':'Curaçao','코트디부아르':'Ivory Coast',
    '에콰도르':'Ecuador','독일':'Germany','일본':'Japan','스웨덴':'Sweden',
    '튀니지':'Tunisia','네덜란드':'Netherlands','튀르키예':'Turkey','미국':'United States',
    '파라과이':'Paraguay','호주':'Australia','한국':'South Korea','대한민국':'South Korea',
    '브라질':'Brazil','아르헨티나':'Argentina','프랑스':'France','스페인':'Spain',
    '잉글랜드':'England','포르투갈':'Portugal','독일':'Germany','스위스':'Switzerland',
    '캐나다':'Canada','멕시코':'Mexico','모로코':'Morocco','세네갈':'Senegal',
    '크로아티아':'Croatia','벨기에':'Belgium','콜롬비아':'Colombia','우루과이':'Uruguay',
    '체코':'Czechia','오스트리아':'Austria','노르웨이':'Norway','덴마크':'Denmark',
    '남아공':'South Africa','이집트':'Egypt','이란':'Iran','파나마':'Panama',
    '가나':'Ghana','보스니아':'Bosnia-Herzegovina','카타르':'Qatar',
    '스코틀랜드':'Scotland','뉴질랜드':'New Zealand','아이티':'Haiti',
    '우즈베키스탄':'Uzbekistan','콩고':'Congo DR','알제리':'Algeria',
    '카보베르데':'Cape Verde Islands','요르단':'Jordan',
}

WC_TEAMS = set(TEAM_MAP.keys())

async def scrape_wc_games(gmts="260074"):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        )
        url = f"https://www.betman.co.kr/main/mainPage/gamebuy/gameSlip.do?gmId=G101&gmTs={gmts}"
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(3000)

        for _ in range(10):
            btn = await page.query_selector("#btnProtoMore")
            if not btn or not await btn.is_visible():
                break
            await btn.click()
            await page.wait_for_timeout(1200)

        blocks = await page.evaluate('''
        () => {
            const result = [];
            document.querySelectorAll(".accordion-content").forEach(block => {
                const btns = [...block.querySelectorAll(".btnChk")].map(b => b.innerText.trim());
                if (btns.length > 0) result.push(btns);
            });
            return result;
        }
        ''')
        await browser.close()
    return blocks

def parse_wc_only(blocks):
    games = {}
    for btns in blocks:
        for i in range(0, len(btns), 3):
            chunk = btns[i:i+3]
            if not chunk:
                continue
            first = chunk[0]
            lines = [l.strip() for l in first.split("\n") if l.strip()]
            team_line = next((l for l in lines if " vs " in l.lower()), lines[0] if lines else "")
            parts = re.split(r"\s+vs\s+", team_line, flags=re.IGNORECASE)
            if len(parts) < 2:
                continue
            home = re.sub(r"_(남자|여자)$", "", parts[0].strip())
            away = re.sub(r"_(남자|여자)$", "", parts[1].strip().split("\n")[0])

            if home not in WC_TEAMS and away not in WC_TEAMS:
                continue

            type_flags = []
            for btn in chunk:
                for line in btn.split("\n"):
                    if line.strip() in ["승","무","패"]:
                        type_flags.append(line.strip())
                        break
            if "무" not in type_flags:
                continue

            def get_odds(text):
                m = re.search(r"(\d+\.\d+)", text)
                return float(m.group(1)) if m else None

            key = f"{home} vs {away}"
            if key not in games:
                games[key] = {
                    "home_ko": home, "away_ko": away,
                    "home": TEAM_MAP.get(home, home),
                    "away": TEAM_MAP.get(away, away),
                    "oh": get_odds(chunk[0]),
                    "od": get_odds(chunk[1]) if len(chunk)>1 else None,
                    "oa": get_odds(chunk[2]) if len(chunk)>2 else None,
                }
    return list(games.values())

def predict_games(games, gmts):
    if not games:
        return "오늘 베트맨에 등록된 월드컵 경기가 없습니다."

    matches = pd.read_csv(os.path.join(WORKDIR, "data/processed/월드컵_matches.csv"))
    fe = FeatureEngineer(n_form=5)
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=True)
    ensemble = EnsemblePredictor()
    tf = TransformerPredictor(seq_len=10)
    try:
        ensemble.load()
        tf.load()
    except FileNotFoundError:
        return "모델 파일 없음. train 먼저 실행 필요."

    pm = PolymarketScraper()
    poly_odds = pm.fetch_championship_odds()
    today = datetime.now().strftime("%Y-%m-%d")

    lines = []
    lines.append(f"⚽ 토토예측기 — 월드컵 승무패 예측")
    lines.append(f"📅 {today}  |  베트맨 gmTs:{gmts}")
    lines.append("─" * 32)

    for g in games:
        home, away = g["home"], g["away"]
        oh, od, oa = g["oh"], g["od"], g["oa"]
        try:
            feats = fe.build_match_features(matches, home, away, today, poly_odds=poly_odds)
            jf = jinx_enc.get_input_features(matches, home, away, today)
            jc = jinx_enc.compute_logit_correction(matches, home, away, today)
            ep = ensemble.predict(feats)
            tp = tf.predict(feats, jf, jc)

            hc = poly_odds.get(home, 0)
            ac = poly_odds.get(away, 0)
            tc = hc + ac
            if tc > 0:
                fp = {
                    "홈 승":   ep["probabilities"]["홈 승"]*0.58 + tp["probabilities"]["홈 승"]*0.37 + (hc/tc*0.72)*100*0.05,
                    "무승부":  ep["probabilities"]["무승부"]*0.65 + tp["probabilities"]["무승부"]*0.35,
                    "원정 승": ep["probabilities"]["원정 승"]*0.58 + tp["probabilities"]["원정 승"]*0.37 + (ac/tc*0.72)*100*0.05,
                }
            else:
                fp = {
                    "홈 승":   ep["probabilities"]["홈 승"]*0.60 + tp["probabilities"]["홈 승"]*0.40,
                    "무승부":  ep["probabilities"]["무승부"]*0.60 + tp["probabilities"]["무승부"]*0.40,
                    "원정 승": ep["probabilities"]["원정 승"]*0.60 + tp["probabilities"]["원정 승"]*0.40,
                }

            # 무승부 보정: 실제 월드컵 무승부 27.8%(정규 시간 기준) 반영
            gap = abs(fp["홈 승"] - fp["원정 승"])
            if gap < 5:    draw_boost = 2.5   # 홈-원정 박빙 → 무승부 강하게 부스트
            elif gap < 10: draw_boost = 1.8
            elif gap < 20: draw_boost = 1.4
            else:          draw_boost = 1.1   # 큰 격차에도 소폭 보정
            fp["무승부"] *= draw_boost
            _total = sum(fp.values())
            fp = {k: round(v / _total * 100, 1) for k, v in fp.items()}

            # 무승부 선택 기준: 보정 후 28% 이상이면 무승부
            draw_pct = fp["무승부"]
            if draw_pct >= 28 or (gap < 12 and draw_pct > 24):
                pred = "무승부"
            else:
                pred = max(fp, key=fp.get)
            conf = fp[pred]
            tier = "🔴" if conf >= 60 else "🟡" if conf >= 45 else "⚪"

            # 밸류벳
            vals = []
            def imp(x): return round(1/x*100,1) if x else 0
            if oh and fp["홈 승"] - imp(oh) > 5: vals.append(f"홈x{oh}")
            if od and fp["무승부"] - imp(od) > 5: vals.append(f"무x{od}")
            if oa and fp["원정 승"] - imp(oa) > 5: vals.append(f"원정x{oa}")

            lines.append(f"{tier} {g['home_ko']} vs {g['away_ko']}")
            lines.append(f"   예측: {pred} ({conf}%)")
            lines.append(f"   배당: 홈{oh} 무{od} 원{oa}")
            lines.append(f"   모델: 홈{fp['홈 승']}% 무{fp['무승부']}% 원{fp['원정 승']}%")
            if vals:
                lines.append(f"   💰 밸류벳: {', '.join(vals)}")
            lines.append("")
        except Exception as e:
            lines.append(f"⚠ {g['home_ko']} vs {g['away_ko']}: 예측 실패 ({e})")
            lines.append("")

    lines.append("🔴=60%+ 🟡=45~60% ⚪=45%미만")
    lines.append("💰=모델확률>베트맨내재확률+5%p")
    return "\n".join(lines)

def main(gmts="260074"):
    print(f"베트맨 경기 수집 중 (gmTs={gmts})...")
    blocks = asyncio.run(scrape_wc_games(gmts))
    games = parse_wc_only(blocks)
    print(f"월드컵 경기 {len(games)}건 수집")
    msg = predict_games(games, gmts)

    # 결과 저장
    out_path = os.path.join(WORKDIR, f"output/telegram_{datetime.now().strftime('%Y%m%d_%H%M')}.txt")
    os.makedirs(os.path.join(WORKDIR, "output"), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(msg)

    print("\n" + "="*50)
    print("TELEGRAM_MESSAGE_START")
    print(msg)
    print("TELEGRAM_MESSAGE_END")
    print("="*50)
    print(f"\n[저장] {out_path}")
    return msg

if __name__ == "__main__":
    gmts = sys.argv[1] if len(sys.argv) > 1 else "260074"
    main(gmts)
