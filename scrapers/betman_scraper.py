"""
베트맨 프로토 승부식 경기 목록 스크래퍼
- 비로그인으로 경기 열람 가능 (로그인은 선택)
- 더보기 버튼 클릭으로 전체 경기 로드
- btnChk 버튼 텍스트에서 팀명/배당 파싱
"""
import asyncio
import json
import re
from playwright.async_api import async_playwright

BETMAN_URL = "https://www.betman.co.kr"
GAME_URL = "https://www.betman.co.kr/main/mainPage/gamebuy/gameSlip.do?gmId=G101"


async def scrape_betman(user_id: str = "", user_pw: str = "", target_gmts: str = "260074") -> list[dict]:
    results = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
            locale="ko-KR",
        )

        # ── 1. 게임 페이지로 이동 ──────────────────────────────
        url = f"{GAME_URL}&gmTs={target_gmts}" if target_gmts else GAME_URL
        print(f"페이지 로드: {url}")
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(3000)

        # ── 2. 더보기 버튼 클릭으로 전체 경기 로드 ─────────────
        more_btn = await page.query_selector("#btnProtoMore, .mbMoreBtn")
        while more_btn and await more_btn.is_visible():
            btn_text = await more_btn.inner_text()
            print(f"  더보기 클릭: {btn_text.strip()}")
            await more_btn.click()
            await page.wait_for_timeout(1500)
            more_btn = await page.query_selector("#btnProtoMore, .mbMoreBtn")
            if more_btn:
                new_text = await more_btn.inner_text()
                if new_text.strip() == btn_text.strip():
                    break  # 변화 없으면 종료

        await page.wait_for_timeout(1000)

        # ── 3. 경기 버튼 그룹 파싱 ────────────────────────────
        # 베트맨은 각 경기를 .accordion-content 또는 .listItem 단위로 묶음
        # btnChk 버튼에 "{팀A} vs {팀B}\n승/무/패\n{배당}" 형태로 데이터 있음
        print("경기 데이터 파싱 중...")

        # 방법 A: JS에서 직접 경기 데이터 추출
        js_games = await page.evaluate("""
        () => {
            const games = [];
            // 각 경기 블록 (.accordion-content li 또는 .gameItem)
            const blocks = document.querySelectorAll('.accordion-content, .gameItem, .listItem');

            blocks.forEach(block => {
                const btns = block.querySelectorAll('.btnChk');
                if (btns.length === 0) return;

                // 경기 번호
                const numEl = block.querySelector('.num, .gameNum, .game-num');
                const gameNo = numEl ? numEl.innerText.trim() : '';

                // 경기 날짜
                const dateEl = block.querySelector('.date, .gameDate, .game-date, time');
                const gameDate = dateEl ? dateEl.innerText.trim() : '';

                // 리그/대회명
                const leagueEl = block.querySelector('.league, .leagueName, .competition');
                const league = leagueEl ? leagueEl.innerText.trim() : '';

                // 버튼에서 팀명/배당 파싱
                const odds = [];
                btns.forEach(btn => {
                    odds.push(btn.innerText.trim());
                });

                games.push({ gameNo, gameDate, league, odds });
            });
            return games;
        }
        """)

        if js_games:
            print(f"  JS 블록 방식: {len(js_games)}개 블록")
            results = _parse_js_blocks(js_games)

        # 방법 B: btnChk 버튼 텍스트 직접 파싱
        if not results:
            print("  버튼 텍스트 직접 파싱...")
            btns = await page.query_selector_all(".btnChk")
            btn_texts = []
            for btn in btns:
                text = await btn.inner_text()
                btn_texts.append(text.strip())
            results = _parse_btn_texts(btn_texts)

        # 방법 C: 페이지 전체 HTML에서 경기 파싱
        if not results:
            print("  HTML 전체 파싱...")
            html = await page.content()
            results = _parse_html_fallback(html)

        await browser.close()

    print(f"수집된 경기: {len(results)}건")
    return results


def _parse_js_blocks(blocks: list[dict]) -> list[dict]:
    """JS 블록 데이터 → 표준 경기 딕셔너리"""
    results = []
    for b in blocks:
        odds_raw = b.get("odds", [])
        # 승/무/패 3버튼 세트씩 묶기
        for i in range(0, len(odds_raw), 3):
            chunk = odds_raw[i:i+3]
            game = _parse_odds_chunk(chunk, b.get("gameNo", ""), b.get("gameDate", ""), b.get("league", ""))
            if game:
                results.append(game)
    return results


def _parse_odds_chunk(chunk: list[str], game_no: str, date: str, league: str) -> dict | None:
    """
    버튼 텍스트 예시:
      "체코 vs 멕시코\n승\n2.15"
      "체코 vs 멕시코\n무\n3.40"
      "체코 vs 멕시코\n패\n3.10"
    또는 승/패만 있는 경우(2버튼):
      "팀A vs 팀B\n승\n1.85"
      "팀A vs 팀B\n패\n1.95"
    """
    if not chunk:
        return None

    # 첫 버튼에서 팀명 추출
    first = chunk[0]
    lines = [l.strip() for l in first.split("\n") if l.strip()]
    if not lines:
        return None

    # 팀명 라인 찾기 (vs 포함)
    team_line = ""
    for line in lines:
        if "vs" in line.lower() or " v " in line:
            team_line = line
            break
    if not team_line and lines:
        team_line = lines[0]

    # 팀 분리
    parts = re.split(r"\s+vs\s+|\s+v\s+", team_line, flags=re.IGNORECASE)
    if len(parts) < 2:
        return None

    home = _clean_team(parts[0])
    away = _clean_team(parts[1])

    # 배당률 추출
    odds_home = odds_draw = odds_away = None

    def extract_odds(text: str) -> float | None:
        m = re.search(r"(\d+\.\d+)", text)
        return float(m.group(1)) if m else None

    if len(chunk) >= 3:
        # 승/무/패
        odds_home = extract_odds(chunk[0])
        odds_draw = extract_odds(chunk[1])
        odds_away = extract_odds(chunk[2])
    elif len(chunk) == 2:
        # 승/패만
        odds_home = extract_odds(chunk[0])
        odds_away = extract_odds(chunk[1])

    if not home or not away:
        return None

    return {
        "game_no": game_no,
        "sport": league,
        "home": home,
        "away": away,
        "date": date,
        "odds_home": odds_home,
        "odds_draw": odds_draw,
        "odds_away": odds_away,
    }


def _parse_btn_texts(texts: list[str]) -> list[dict]:
    """버튼 텍스트 리스트 → 경기 목록 (3개씩 묶기)"""
    results = []
    i = 0
    while i < len(texts):
        chunk = texts[i:i+3]
        game = _parse_odds_chunk(chunk, str(i // 3 + 1), "", "")
        if game:
            results.append(game)
            i += 3
        else:
            i += 1
    return results


def _parse_html_fallback(html: str) -> list[dict]:
    """최후 수단: HTML 전체에서 vs 패턴 + 배당 파싱"""
    results = []
    matches = re.findall(
        r"([가-힣A-Za-z_\s]{2,30})\s*vs\s*([가-힣A-Za-z_\s]{2,30})",
        html, re.IGNORECASE
    )
    seen = set()
    for home, away in matches:
        home = _clean_team(home)
        away = _clean_team(away)
        key = f"{home}|{away}"
        if key in seen or not home or not away or len(home) < 2 or len(away) < 2:
            continue
        # 흔한 노이즈 제거
        if any(w in home for w in ["input", "span", "div", "class", "http"]):
            continue
        seen.add(key)
        results.append({"home": home, "away": away, "game_no": "", "sport": "", "date": "", "odds_home": None, "odds_draw": None, "odds_away": None})
    return results[:50]


def _clean_team(name: str) -> str:
    name = re.sub(r"_(남자|여자|남|여)$", "", name.strip())
    name = re.sub(r"^\d+\s*", "", name)
    return name.strip()


def run_scrape(user_id: str = "", user_pw: str = "", gmts: str = "260074") -> list[dict]:
    return asyncio.run(scrape_betman(user_id, user_pw, gmts))


if __name__ == "__main__":
    import sys
    gmts = sys.argv[1] if len(sys.argv) > 1 else "260074"
    games = run_scrape(gmts=gmts)
    print(json.dumps(games, ensure_ascii=False, indent=2))
