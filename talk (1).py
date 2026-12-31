# Claude(AI)가 만든 코드입니다. 수업 코드를 바탕으로 작성했습니다.
#
# 마음 진정 도우미 (2/2) talk.py : 귀, 두뇌, 입
#   vision.py가 보낸 이벤트를 읽고, 말하고(Piper), 듣고(Whisper), 대답한다(Gemma).
#
# 실행: 터미널 2개. 이 파일을 먼저 켜고, "준비됐습니다"가 나오면 vision.py를 켠다. (종료: Ctrl+C)
#
# 심박수를 잰 뒤의 흐름
#   1. 평소 값과 비교해서 말해준다
#   2. 평소보다 높으면 묻지 않고 바로 1분 호흡 안내로 넘어간다 -> 다시 재기 -> 전후 비교
#      높지 않으면 "같이 숨 쉬어볼까요?" 하고 묻고 듣는다
#        "네"      -> 1분 호흡 안내 -> 다시 재기 -> 전후 비교
#        "아니요"  -> 끝
#        질문      -> Gemma가 기록을 보고 대답
#
# 시연 모드: vision.py에서 d를 누르면 켜진다. 정해 둔 예시 값으로 흐름만 보여주고, 기록에는 남기지 않는다.
#
# 숫자 계산과 비교는 모두 코드가 한다. Gemma는 계산된 사실을 말로 풀어 주기만 한다.
#
# 교안에 있는 것: JSON으로 프로그램 나누기(06-A), STT와 TTS(06-C), 로컬 Gemma(05-F),
#               Prompt 구성(05-D), Summary Memory(05-E)
#
# 주의: 의료용이 아니라 참고용이다.

import hashlib
import json
import os
import re
import subprocess
import time
import wave
from datetime import datetime

import numpy as np

# ==================== 직접 조절하는 값 ====================
SPEAKER = "plughw:1,0"      # None이면 기본 스피커. 소리가 안 나면 aplay -l 을 보고 "plughw:2,0"처럼 쓴다
MIC_DEVICE = None           # None이면 USB 마이크를 찾아서 쓴다. 직접 정하려면 "plughw:2,0"처럼 쓴다
RECORD_SECONDS = 5          # 한 번에 듣는 시간 (초)
MIN_VOLUME = 150            # 녹음한 소리가 이보다 작으면 아무 말도 안 한 것으로 본다

INHALE, EXHALE, BREATHS = 4, 6, 6   # 4초 들이쉬고 6초 내쉬기를 6번 = 1분
HIGH_DIFF = 8               # 평소보다 이만큼 높으면 "빨라요"라고 말한다 (BPM)
HIGH_BPM = 100              # 평소 값을 아직 모를 때는 이 이상이면 높은 것으로 본다 (BPM)
DEMO_USUAL = 75             # 시연 모드에서 쓰는 평소 값 (예시)
SAME_DIFF = 3               # 전후 차이가 이 이하면 "비슷해요"라고 말한다 (BPM)
MIN_RECORDS = 3             # 평소 값을 알려면 필요한 기록 수
MAX_TURNS = 5               # 한 번에 이어서 대화하는 횟수

GEMMA_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
INPUT_WAV = "src/audio/input.wav"
OUTPUT_WAV = "src/audio/response.wav"
VOICE_DIR = "src/audio/voice"               # 자주 하는 말을 미리 만들어 두는 곳

EVENT_PATH = "src/output/vision_event.json"
STATE_PATH = "src/output/talk_state.json"
HISTORY_PATH = "src/output/history.json"
# ==========================================================

HELLO = "안녕하세요. 손바닥을 1초 동안 보여 주시면 심박수를 재 드릴게요."
TEST = "소리가 들리면 준비가 끝났어요."
START = "측정을 시작할게요. 카메라를 보고 가만히 계세요."
DONE = "측정이 끝났어요."
WEAK = "신호가 약해서 재지 못했어요. 밝은 곳에서 손바닥을 다시 보여 주세요."
CANCEL = "측정을 그만둘게요. 다시 재려면 손바닥을 보여 주세요."
ASK = "네, 궁금한 걸 말씀해 주세요."
READY = "좋아요. 화면의 원을 보면서 같이 숨 쉬어요."
FOLLOW = "화면의 원을 보면서 천천히 따라 해 주세요."
IN, OUT = "들이쉬세요.", "내쉬세요."
AGAIN = "잘하셨어요. 이제 다시 재 볼게요. 카메라를 봐 주세요."
BYE = "네, 언제든 다시 불러 주세요."
NO_GEMMA = "지금은 질문에 대답할 수 없어요."
EMERGENCY = "지금 많이 아프거나 숨쉬기 힘들면 바로 일일구(119)에 전화하고, 주변 사람에게 도움을 요청하세요."
SUPPORT = "많이 힘드셨겠어요. 혼자 견디지 않으셔도 돼요. 자살예방 상담전화 일공구(109)에서 언제든 이야기를 들어 줘요."
MOVES = ["카메라를 봐 주세요", "움직이지 말고 가만히 있어 주세요",
         "화면 가운데로 가까이 오세요", "얼굴이 안 보여요"]      # vision.py의 경고와 같은 문장
FIXED = [TEST, HELLO, START, DONE, WEAK, CANCEL, ASK, READY, FOLLOW, IN, OUT, AGAIN, BYE,
         NO_GEMMA, EMERGENCY, SUPPORT] + MOVES


# ==================== 1. vision.py와 주고받기 (교안 06 A-7) ====================
def save_json(path, data):
    with open(path + ".tmp", "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)     # 다 쓴 뒤에 이름을 바꾼다


def load_json(path):
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


done = 0        # 마지막으로 처리를 끝낸 이벤트 번호


# 지금 무엇을 하는지 vision.py에 알린다. 화면의 자막과 호흡 원이 이 값을 보고 그려진다
def set_state(state, text="", **data):
    save_json(STATE_PATH, {"pid": os.getpid(), "done": done, "state": state,
                           "text": text, "start": time.time(), **data})


# ==================== 2. 말하기 (Piper, 교안 06-C) ====================
DIGITS = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
HOURS = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉", "열", "열한", "열두"]


# 88 -> 팔십팔
def read_number(number):
    if number == 0:
        return "영"
    if number > 9999:
        return " ".join(DIGITS[int(d)] or "영" for d in str(number))
    text = ""
    for unit, name in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
        digit = number // unit % 10
        if digit:
            text += ("" if digit == 1 and name else DIGITS[digit]) + name
    return text


# 화면용 문장을 읽기 좋은 문장으로 바꾼다. "오후 3시 12분" -> "오후 세시 십이분"
def make_readable(text):
    text = re.sub(r"\(.*?\)", "", text)          # 괄호 안은 화면에만 보여준다
    text = text.replace("BPM", "").replace("bpm", "")
    text = re.sub(r"(\d+)시(?!간)", lambda m: (HOURS[int(m[1])] if 0 < int(m[1]) <= 12
                                             else read_number(int(m[1]))) + "시", text)
    text = re.sub(r"(\d+)\.(\d+)", lambda m: read_number(int(m[1])) + "점 " + read_number(int(m[2])), text)
    text = re.sub(r"\d+", lambda m: read_number(int(m[0])), text)
    text = re.sub(r"[^가-힣a-zA-Z .,?!]", " ", text)       # 이모지와 별표 같은 기호를 지운다
    return re.sub(r"\s+", " ", text).strip()


def make_voice(text, path):
    subprocess.run([PIPER_PYTHON, "-m", "piper", "-m", PIPER_MODEL, "-f", path, "--", make_readable(text)],
                   check=True, capture_output=True)


# 자주 하는 말의 파일 이름. 문장이 바뀌면 이름도 바뀌어서 새로 만들어진다
def voice_path(text):
    return f"{VOICE_DIR}/{hashlib.md5(text.encode()).hexdigest()[:12]}.wav"


# 소리 파일을 재생하는 명령
def play_command(path):
    if SPEAKER:     # 스피커를 직접 정했으면, 다른 프로그램이 잡고 있지 않게 잠깐 비켜 둔다 (녹음할 때와 같은 방법)
        return ["pasuspender", "--", "aplay", "-q", "-D", SPEAKER, path]
    return ["aplay", "-q", path]


def speak(text):
    print("[도우미]", text)
    set_state("speak", text)
    path = voice_path(text)
    try:
        if not os.path.exists(path):        # 미리 만든 말이 아니면 지금 만든다
            path = OUTPUT_WAV
            make_voice(text, path)
        subprocess.run(play_command(path), check=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        print("음성을 내보내지 못했습니다:", error, getattr(error, "stderr", None) or "")
        time.sleep(2)                       # 소리가 안 나도 자막은 읽을 수 있게


# ==================== 3. 듣기 (Whisper, 교안 06-C) ====================
# arecord -l 의 "card 2: ... USB ..., device 0: ..." 줄에서 마이크 번호를 찾는다
def find_mic():
    try:
        output = subprocess.run(["arecord", "-l"], capture_output=True, text=True,
                                env={**os.environ, "LC_ALL": "C"}).stdout
    except OSError:
        output = ""
    for line in output.splitlines():
        found = re.match(r"card (\d+):.*device (\d+):", line)
        if found and "USB" in line.upper():
            return f"plughw:{found[1]},{found[2]}"
    return "plughw:2,0"


# 0.5초씩 잘라서 가장 큰 소리의 크기를 구한다
def get_volume(path):
    with wave.open(path) as file:
        sound = np.frombuffer(file.readframes(file.getnframes()), np.int16).astype(float)
    return max([np.sqrt(np.mean(part ** 2)) for part in
                (sound[i:i + 8000] for i in range(0, len(sound), 8000))], default=0)


# 들은 말을 글자로 돌려준다. 아무 말도 없으면 빈 글자
def listen():
    set_state("listen", seconds=RECORD_SECONDS)
    try:
        subprocess.run(["pasuspender", "--", "arecord", "-q", "-D", mic, "-f", "S16_LE", "-r", "16000",
                        "-c", "1", "-d", str(RECORD_SECONDS), INPUT_WAV], check=True)
        volume = get_volume(INPUT_WAV)
        if volume < MIN_VOLUME:             # 조용할 때 Whisper가 없는 말을 지어내는 것을 막는다
            print(f"[들음] (조용함, 소리 크기 {volume:.0f})")
            return ""
        set_state("think", "말씀을 글자로 바꾸고 있어요")
        result = subprocess.run([WHISPER_PATH, "-m", WHISPER_MODEL, "-f", INPUT_WAV, "-l", "ko",
                                 "--no-timestamps"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        print("듣지 못했습니다. arecord -l 로 마이크 번호를 확인해 MIC_DEVICE에 적어 주세요:", error)
        return ""
    text = re.sub(r"\[.*?\]|\(.*?\)", "", result.stdout)    # [음악], (박수) 같은 표시를 지운다
    text = " ".join(text.split())
    print(f"[들음] {text} (소리 크기 {volume:.0f})")
    return text


# 들은 말을 "yes", "no", "emergency", "support", "question", ""로 나눈다. 정해진 낱말로 고르므로 항상 똑같이 동작한다
def sort_answer(text):
    short = re.sub(r"[^가-힣]", "", text)
    if not short:
        return ""
    if re.search(r"죽고싶|죽고만싶|자살|자해|살기싫|사라지고싶", short):
        return "support"
    if re.search(r"가슴이(너무|많이)?(아프|아파|답답)|(?<!한)숨(을|이)?(못|안|막)|쓰러질|기절", short):
        return "emergency"
    if re.search(r"언제|얼마|몇|왜|뭐|무엇|무슨|어때|어떻|어떤|알려|말해|설명|평소|기록|높았|높아|낮았|낮아|정상|심박|맥박", short):
        return "question"
    if re.search(r"아니|싫|됐어|됐습|괜찮|나중|다음에|그만|종료|안할|안해|필요없|끝|고마|감사", short):
        return "no" if len(short) <= 12 else "question"
    if re.search(r"^(네|예|응|어)+$|^(네|예|응|어)?(그래|좋|오케이|할|하자|해|부탁|시작)|호흡|숨쉬|해볼|할래|하자|좋아", short):
        return "yes" if len(short) <= 15 else "question"
    return "question"


# ==================== 4. 기록과 비교 (계산은 전부 여기서) ====================
history = load_json(HISTORY_PATH) or {"records": [], "summary": ""}
records = history["records"]        # {"time": "2026-12-30 15:12", "bpm": 72, "kind": "before"}

demo = False            # 시연 모드인지. vision.py가 이벤트마다 알려준다
demo_records = []       # 시연 모드의 예시 값. 파일에 저장하지 않는다


# 시연 모드를 켜거나 끌 때, 예시 값과 그때 나눈 대화를 비워서 진짜 기록과 섞이지 않게 한다
def set_demo(new_demo):
    global demo
    if new_demo != demo:
        demo = new_demo
        demo_records.clear()
        recent.clear()


def get_records():
    return demo_records if demo else records


def save_history():
    save_json(HISTORY_PATH, history)


# "2026-12-30 15:12" -> "오후 3시 12분"
def korean_time(text):
    t = datetime.strptime(text, "%Y-%m-%d %H:%M")
    return f"{'오전' if t.hour < 12 else '오후'} {t.hour % 12 or 12}시 {t.minute}분"


# 평소 값 = 호흡하기 전에 잰 최근 20개의 가운데 값. 튀는 값이 하나 있어도 덜 흔들린다
def get_usual(items):
    if demo:
        return DEMO_USUAL
    before = [r["bpm"] for r in items if r["kind"] == "before"][-20:]
    return int(round(float(np.median(before)))) if len(before) >= MIN_RECORDS else None


def add_record(bpm, kind):
    get_records().append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "bpm": bpm, "kind": kind})
    if not demo:
        save_history()


# 평소보다 높은지. 평소 값을 아직 모르면 HIGH_BPM으로 정한다
def is_high(bpm):
    usual = get_usual(records)
    return bpm >= HIGH_BPM if usual is None else bpm - usual >= HIGH_DIFF


# 처음 잰 값을 평소 값과 비교하는 문장
def compare_usual(bpm):
    usual = get_usual(records)      # 방금 잰 값을 넣기 전의 기록으로 계산한다
    if usual is None:
        return f"심박수가 {bpm} 나왔어요." + (" 조금 높은 편이에요." if is_high(bpm) else "")
    if bpm - usual >= HIGH_DIFF:
        return f"지금 심박수는 {bpm}, 평소보다 {bpm - usual} 높아요. 방금 움직였다면 그래서일 수도 있어요."
    if usual - bpm >= HIGH_DIFF:
        return f"지금 심박수는 {bpm}, 평소보다 {usual - bpm} 낮아요."
    return f"지금 심박수는 {bpm}, 평소와 비슷해요."


# 호흡하기 전에 잰 값을 찾는다. 15분보다 오래됐으면 이번 호흡과 상관없는 값이므로 쓰지 않는다
def find_before():
    for record in reversed(get_records()):
        if record["kind"] == "before":
            passed = datetime.now() - datetime.strptime(record["time"], "%Y-%m-%d %H:%M")
            return record["bpm"] if passed.total_seconds() < 15 * 60 else None
    return None


# 호흡 전과 후를 비교하는 문장
def compare_breath(before, after):
    ro = "으로" if after % 10 in (0, 3, 6) else "로"     # 팔십으로, 칠십이로
    if before - after > SAME_DIFF:
        return f"{before}에서 {after}{ro} {before - after} 내려왔어요. 잘하셨어요."
    if after - before > SAME_DIFF:
        return f"{before}에서 {after}{ro} 조금 올랐어요. 한 번에 안 내려와도 괜찮아요. 편하게 쉬어 보세요."
    return f"{before}에서 {after}{ro} 거의 비슷해요. 한 번에 안 내려와도 괜찮아요."


# Gemma에게 줄 사실들. 최고, 최저, 평균을 코드가 미리 계산해 둔다
def make_facts():
    today = datetime.now().strftime("%Y-%m-%d")
    items = [r for r in get_records() if r["time"].startswith(today)]
    lines = [f"- 지금 시각: {korean_time(datetime.now().strftime('%Y-%m-%d %H:%M'))}"]
    usual = get_usual(records)
    if usual:
        lines.append(f"- 평소 심박수: {usual}")
    if not items:
        return "\n".join(lines + ["- 오늘 잰 기록: 없음"])
    high, low = max(items, key=lambda r: r["bpm"]), min(items, key=lambda r: r["bpm"])
    lines += [
        f"- 오늘 잰 횟수: {len(items)}번",
        f"- 가장 최근: {korean_time(items[-1]['time'])}, {items[-1]['bpm']}",
        f"- 오늘 가장 높았던 때: {korean_time(high['time'])}, {high['bpm']}",
        f"- 오늘 가장 낮았던 때: {korean_time(low['time'])}, {low['bpm']}",
        f"- 오늘 평균: {round(sum(r['bpm'] for r in items) / len(items))}",
        "- 오늘 기록: " + " / ".join(
            f"{korean_time(r['time'])} {r['bpm']}{'(호흡 후)' if r['kind'] == 'after' else ''}" for r in items[-6:]),
    ]
    return "\n".join(lines)


# ==================== 5. 대답하기 (Gemma, 교안 05) ====================
recent = []         # 최근 대화. 오래된 것은 요약해서 history["summary"]에 넣는다 (Summary Memory)


def ask_gemma(messages, max_tokens):
    response = llm.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.3)
    return response["choices"][0]["message"]["content"].strip()


def answer_question(question):
    if llm is None:
        return NO_GEMMA
    set_state("think", question)
    system = f"""Instruction:
너는 심박수를 재 주는 '마음 진정 도우미'야. 사용자의 질문에 따뜻한 존댓말로 대답해.

Context:
{make_facts()}
- 이전 대화 요약: {history['summary'] or '없음'}

Constraint:
심박수 숫자와 시각은 Context에 있는 것만 그대로 말해. 없으면 모른다고 해.
너는 의사가 아니야. 병을 진단하거나 약을 권하지 마. 몸이 걱정된다고 하면 병원에 가 보라고 해.
질문은 음성 인식 결과라서 글자가 조금 틀릴 수 있어.

Output Format:
한국어 두 문장 이내. 목록, 기호, 이모지는 쓰지 마."""
    try:
        answer = ask_gemma([{"role": "system", "content": system}, *recent[-4:],
                            {"role": "user", "content": question}], 120)
    except Exception as error:      # 메모리 부족 등으로 실패해도 프로그램은 계속 돈다
        print("Gemma가 대답하지 못했습니다:", error)
        return NO_GEMMA
    answer = " ".join(re.sub(r"[^가-힣a-zA-Z0-9 .,?!%:~()]", " ", answer).split())  # 별표와 이모지 지우기
    if not answer:
        return NO_GEMMA
    recent.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    return answer


# 대화가 4개보다 많이 쌓이면, 마지막 2개만 남기고 나머지는 요약으로 바꾼다 (교안 05-E)
def update_summary():
    if demo or llm is None or len(recent) <= 4:
        return
    old = "\n".join(f"{m['role']}: {m['content']}" for m in recent[:-2])
    prompt = f"""다음은 사용자와 도우미의 이전 대화야.
이후 대화에서 필요한 사용자의 정보만 두 문장 이내로 요약해줘. 심박수 숫자는 빼줘.

이전 요약: {history['summary'] or '없음'}
대화:
{old}

요약:"""
    try:
        history["summary"] = ask_gemma([{"role": "user", "content": prompt}], 100)
    except Exception as error:
        print("요약하지 못했습니다:", error)
        return
    del recent[:-2]
    save_history()


# ==================== 6. 호흡 안내와 대화 ====================
def guide_breath(first=READY):
    speak(first)
    start = time.time() + 0.5
    # 시작 시각을 화면에도 똑같이 알려줘서, 원과 목소리의 박자를 맞춘다
    set_state("breathe", start=start, inhale=INHALE, exhale=EXHALE, count=BREATHS)
    for i in range(BREATHS):
        for text, offset in ((IN, 0), (OUT, INHALE)):
            # 기다릴 시간을 매번 시작 시각부터 계산해서, 뒤로 갈수록 밀리지 않게 한다
            time.sleep(max(0, start + i * (INHALE + EXHALE) + offset - time.time()))
            try:
                subprocess.Popen(play_command(voice_path(text)))     # 소리가 끝나기를 기다리지 않는다
            except OSError as error:
                print("음성을 내보내지 못했습니다:", error)
    time.sleep(max(0, start + BREATHS * (INHALE + EXHALE) - time.time()))
    speak(AGAIN)


# 듣고 대답하기를 반복한다. 호흡을 하기로 하면 True
def talk_together():
    for _ in range(MAX_TURNS):
        text = listen()
        answer = sort_answer(text)
        if answer == "yes":
            return True
        if answer in ("", "no"):
            speak(BYE)
            return False
        if answer == "emergency":
            speak(EMERGENCY)
            return False
        if answer == "support":
            speak(SUPPORT)
            return False
        speak(answer_question(text))
    speak(BYE)
    return False


# 이벤트 하나를 처리한다. 다음 상태("idle" 또는 "remeasure")를 돌려준다
def handle(event):
    name = event["event"]
    set_demo(event.get("demo", False))
    print("[받음]", name, "(시연 모드)" if demo else "")

    # 사람, 시작, 움직임 안내는 늦게 말하면 이상하므로 6초가 지났으면 버린다
    if name in ("person", "start", "move"):
        late = time.time() - event["id"]
        if late > 6:
            print(f"[건너뜀] {late:.0f}초 늦어서 말하지 않음")
        else:
            speak({"person": HELLO, "start": START}.get(name) or event["text"])
        return "idle"
    if name in ("weak", "cancel"):
        speak(WEAK if name == "weak" else CANCEL)
        return "idle"

    if name == "result":
        bpm = event["bpm"]
        speak(DONE)
        before = find_before()
        if event["kind"] == "after" and before is not None:
            text = compare_breath(before, bpm) + " 궁금한 게 있으면 말씀해 주세요."
        elif event["kind"] == "before" and is_high(bpm):        # 높으면 묻지 않고 바로 호흡으로
            text = compare_usual(bpm) + " 지금부터 1분 동안 같이 숨 쉬어요."
            add_record(bpm, "before")
            speak(text)
            guide_breath(FOLLOW)
            return "remeasure"
        else:
            text = compare_usual(bpm) + " 1분만 같이 숨 쉬어볼까요?"
        add_record(bpm, event["kind"])
        speak(text)
    elif name == "ask":
        speak(ASK)
    else:
        return "idle"

    if talk_together():
        guide_breath()
        return "remeasure"
    return "idle"


# ==================== 7. 준비 ====================
os.makedirs(VOICE_DIR, exist_ok=True)
os.makedirs("src/output", exist_ok=True)

print("1/3 Gemma를 불러오는 중...")
try:
    from llama_cpp import Llama
    llm = Llama(model_path=GEMMA_PATH, n_gpu_layers=-1, n_ctx=2048, n_batch=32, n_ubatch=32, verbose=False)
except Exception as error:      # Gemma가 없어도 측정, 비교, 호흡 안내는 된다
    llm = None
    print("Gemma를 불러오지 못했습니다. 질문에 대답하는 기능만 빼고 시작합니다:", error)

print("2/3 자주 하는 말을 만드는 중... (처음 한 번만 오래 걸립니다)")
for line in FIXED:
    if not os.path.exists(voice_path(line)):
        try:
            make_voice(line, OUTPUT_WAV)
            os.replace(OUTPUT_WAV, voice_path(line))
        except (OSError, subprocess.CalledProcessError) as error:
            print("Piper로 음성을 만들지 못했습니다. .piper_venv와 모델 경로를 확인하세요:", error)
            break

mic = MIC_DEVICE or find_mic()
print("3/3 마이크:", mic)


# ==================== 8. 반복: 새 이벤트를 기다린다 ====================
old_event = load_json(EVENT_PATH)
done = old_event["id"] if old_event else 0      # 켜기 전에 있던 이벤트는 무시한다
speak(TEST)         # 여기서 소리가 안 들리면 스피커 문제다
set_state("idle")
print("준비됐습니다. 이제 다른 터미널에서 vision.py를 켜세요. (종료: Ctrl+C)")

try:
    while True:
        event = load_json(EVENT_PATH)
        if event and event["id"] > done:
            next_state = handle(event)
            done = event["id"]
            set_state(next_state)
            if next_state == "idle":
                update_summary()
        time.sleep(0.1)     # CPU를 계속 쓰지 않도록 잠시 쉰다
except KeyboardInterrupt:
    print("\n종료합니다.")
finally:
    if os.path.exists(STATE_PATH):
        os.remove(STATE_PATH)       # vision.py가 talk.py가 꺼진 것을 알 수 있게
