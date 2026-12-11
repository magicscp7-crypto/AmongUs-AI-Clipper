from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from src.core.config import load_crew_profile, load_settings
from src.core.media import resolve_ffmpeg_bin
from src.core.models import (
    BwEffectWindow,
    ClipPlan,
    ClipSegment,
    MatchAudioResult,
    MatchEDL,
    MatchSegment,
    MeetingPlayerSlot,
    MeetingWindow,
    PunchlineCallout,
    SfxCue,
    Utterance,
)
from src.llm.skill_loader import SkillLoader
from src.pipeline.orchestrator import run_full_video_pipeline
from src.pipeline.stage2_audio import (
    bind_sequential_mic_speakers,
    correct_transcript_names_from_meetings,
)
from src.pipeline.stage4_render import run_stage4_render
from src.web.app import app


def _make_synthetic_au_video(out_path: Path, settings) -> Path:
    """Create a short 12-second synthetic MP4 with audio track for end-to-end FFmpeg & pipeline testing."""
    ffmpeg = resolve_ffmpeg_bin(settings)
    # 2s black opening + 10s blue-grey action/meeting test pattern + 440Hz sine audio
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x360:d=2:r=15",
        "-f",
        "lavfi",
        "-i",
        "color=c=#334455:s=640x360:d=10:r=15",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=12",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"合成测试视频失败: {proc.stderr[-400:]}"
    return out_path


def test_skill_loader_and_hotwords():
    settings = load_settings()
    crew = load_crew_profile(settings)
    loader = SkillLoader(settings, crew)
    all_roles = loader.load_all_roles()
    assert len(all_roles) >= 20
    matched = loader.match_relevant_roles("警长", "我怀疑阿紫是小丑，别投他，换票师注意一下")
    names = {r.name for r in matched}
    assert {"警长", "小丑", "换票师"}.issubset(names)
    hotwords = crew.build_hotwords(all_roles)
    assert "警长" in hotwords and "违宪" in hotwords


def test_sequential_mic_binding():
    from src.pipeline.stage1_vision import _build_sequential_speaking_order

    settings = load_settings()
    crew = load_crew_profile(settings)
    # 3x2 grid with 1 dead player and reporter in row 1 col 0 -> must wrap to row 0 col 0!
    slots = [
        MeetingPlayerSlot(grid_index=0, row=0, col=0, name="TouKa", alive=True),
        MeetingPlayerSlot(grid_index=1, row=0, col=1, name="肖恩", alive=True),
        MeetingPlayerSlot(grid_index=2, row=0, col=2, name="小羊", alive=False),  # dead -> skipped
        MeetingPlayerSlot(grid_index=3, row=1, col=0, name="陆语", alive=True, is_reporter=True),
        MeetingPlayerSlot(grid_index=4, row=1, col=1, name="释行", alive=True),
    ]
    order = _build_sequential_speaking_order(slots)
    assert order == ["陆语", "释行", "TouKa", "肖恩"]

    meeting = MeetingWindow(
        meeting_index=1,
        start_sec=20.0,
        end_sec=90.0,
        reporter="陆语",
        players=slots,
        speaking_order=order,
    )
    # Multi-chunk speech by 陆语 (must NOT jump to next speaker mid-turn!), then pass -> 释行 -> pass -> TouKa -> self-intro 肖恩
    utts = [
        Utterance(start_sec=22.0, end_sec=30.0, abs_start_sec=22.0, abs_end_sec=30.0, speaker_cluster="", text="陆语发言啊，我在配电室看到尸体了"),
        Utterance(start_sec=30.5, end_sec=38.0, abs_start_sec=30.5, abs_end_sec=38.0, speaker_cluster="", text="我刚贴完胶带就进去了，我先过吧"),
        Utterance(start_sec=39.0, end_sec=46.0, abs_start_sec=39.0, abs_end_sec=46.0, speaker_cluster="", text="我一直在医疗室做任务，下一个"),
        Utterance(start_sec=47.0, end_sec=52.0, abs_start_sec=47.0, abs_end_sec=52.0, speaker_cluster="", text="我挂机了一下，过了"),
        Utterance(start_sec=53.0, end_sec=60.0, abs_start_sec=53.0, abs_end_sec=60.0, speaker_cluster="", text="这里是肖恩，我保苏瓦"),
    ]
    bound = bind_sequential_mic_speakers(utts, [meeting], crew, settings.audio.turn_pass_keywords)
    assert [u.speaker_name for u in bound] == ["陆语", "陆语", "释行", "TouKa", "肖恩"]


def test_full_pipeline_end_to_end_offline(tmp_path: Path):
    settings = load_settings()
    settings.paths.cache_dir = str(tmp_path / "cache")
    settings.paths.output_dir = str(tmp_path / "outputs")
    settings.audio.asr_backend = "mock"
    settings.vision.min_match_duration_sec = 5.0
    settings.render.width = 640
    settings.render.height = 360
    settings.render.fps = 15
    settings.render.normalize_loudness = False
    settings.llm.default_api_key = ""
    settings.llm.vlm.api_key = ""
    settings.llm.analyst.api_key = ""
    settings.llm.director.api_key = ""

    video_path = _make_synthetic_au_video(tmp_path / "synthetic_au.mp4", settings)
    crew = load_crew_profile(settings)
    res = run_full_video_pipeline(str(video_path), settings=settings, crew=crew)

    index_file = res["index"]
    assert len(index_file.matches) >= 1
    first_mid = index_file.matches[0].match_id
    edl = res["results"][first_mid]["edl"]
    # Verify full_recap is 100% continuous (no jump-cuts!)
    segs = edl.full_recap.segments
    assert segs[0].start_sec == 0.0
    for i in range(1, len(segs)):
        assert abs(segs[i].start_sec - segs[i - 1].end_sec) < 0.05
    render_res = res["results"][first_mid]["render"]
    assert len(render_res.clips) >= 2  # 1 full_recap + >=1 short_clip
    for clip in render_res.clips:
        assert Path(clip.output_path).exists()
        assert Path(clip.output_path).stat().st_size > 1000
        assert Path(clip.subtitle_path).exists()


def _sample_test_crew():
    from src.core.config import CrewProfile, PlayerProfile

    return CrewProfile(
        players=[
            PlayerProfile(game_id="释行", aliases=["梓行", "蒋行"], color="灰"),
            PlayerProfile(game_id="TouKa", aliases=["托卡"], color="红"),
            PlayerProfile(game_id="陆语", aliases=["路羽", "陆羽"], color="紫"),
            PlayerProfile(game_id="志猛叔叔", aliases=["字母叔叔"], color="橙"),
            PlayerProfile(game_id="阿力力", aliases=["阿丽丽"], color="蓝"),
            PlayerProfile(game_id="小羊", aliases=["小杨", "小 羊"], color="粉"),
            PlayerProfile(game_id="雪降Bushi", aliases=["雪降"], color="浅蓝"),
            PlayerProfile(game_id="结城 理", aliases=["节生里"], color="绿"),
        ]
    )


def test_transcript_name_correction_from_meetings():
    crew = _sample_test_crew()
    meeting = MeetingWindow(
        meeting_index=1,
        start_sec=60.0,
        end_sec=180.0,
        reporter="陆语",
        speaking_order=["陆语", "TouKa", "志猛叔叔", "梓行", "小羊"],
    )
    utts = [
        Utterance(
            start_sec=70.0,
            end_sec=75.0,
            abs_start_sec=70.0,
            abs_end_sec=75.0,
            text="我怀疑字母叔叔和路羽在配件室刀了小杨，托卡在旁边拍景，路羽还是失意者",
        )
    ]
    fixed = correct_transcript_names_from_meetings(utts, [meeting], crew)
    assert meeting.speaking_order[3] == "释行"
    assert fixed[0].text == "我怀疑志猛叔叔和陆语在配电室刀了小羊，TouKa在旁边拍警，陆语还是失忆者"


def test_v2_fantang_engine_bgm_sfx_callouts_bw(tmp_path: Path):
    """Verify V2 FFmpeg multi-mood BGM ducking, SFX mixing, ASS pop-in callouts, and B&W crash FX."""
    settings = load_settings()
    settings.paths.cache_dir = str(tmp_path / "cache")
    settings.paths.output_dir = str(tmp_path / "outputs")
    settings.paths.assets_dir = str(tmp_path / "assets")
    settings.render.width = 640
    settings.render.height = 360
    settings.render.fps = 15
    settings.render.normalize_loudness = False

    ffmpeg = resolve_ffmpeg_bin(settings)
    video_path = _make_synthetic_au_video(tmp_path / "v2_test.mp4", settings)

    # Create temporary WAV files only inside tmp_path to exercise real FFmpeg BGM + SFX mixing
    bgm_ff = tmp_path / "assets" / "bgm" / "fastforward" / "test_ff.wav"
    sfx_clown = tmp_path / "assets" / "sfx" / "clown" / "test_clown.wav"
    bgm_ff.parent.mkdir(parents=True, exist_ok=True)
    sfx_clown.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg, "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=4", str(bgm_ff)], check=True, capture_output=True)
    subprocess.run([ffmpeg, "-y", "-f", "lavfi", "-i", "sine=frequency=660:duration=0.6", str(sfx_clown)], check=True, capture_output=True)

    from src.core.cache import CacheManager
    crew = load_crew_profile(settings)
    cache = CacheManager(settings, "v2_unit_test")
    match = MatchSegment(match_id="match_01", index=1, start_sec=0.0, end_sec=12.0, duration_sec=12.0)
    audio = MatchAudioResult(
        match_id="match_01",
        utterances=[
            Utterance(start_sec=1.0, end_sec=4.0, abs_start_sec=1.0, abs_end_sec=4.0, speaker_name="释行", text="我保陆语绝对好人"),
        ],
    )
    plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="V2 饭堂测试",
        segments=[
            ClipSegment(start_sec=0.0, end_sec=5.0, speed=1.0, mute=False, role="normal", bgm_mood="suspense"),
            ClipSegment(start_sec=5.0, end_sec=11.0, speed=3.0, mute=True, role="speedup", bgm_mood="fastforward", summary_text="TS、肖恩常规报任务过麦"),
        ],
        sfx_cues=[SfxCue(timestamp_sec=2.5, sfx_type="clown", source="ai", reason="毒奶")],
        callouts=[PunchlineCallout(start_sec=2.0, duration_sec=2.5, text="🤡 经典毒奶：用生命保真凶", style="clown")],
        bw_windows=[BwEffectWindow(start_sec=2.5, end_sec=4.0, reason="翻车瞬间")],
    )
    edl = MatchEDL(match_id="match_01", full_recap=plan, short_clips=[])
    res = run_stage4_render(video_path, True, match, audio, edl, cache, settings, crew, force=True)
    assert len(res.clips) == 1
    out_mp4 = Path(res.clips[0].output_path)
    out_ass = Path(res.clips[0].subtitle_path)
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    ass_txt = out_ass.read_text(encoding="utf-8")
    assert "CalloutClown" in ass_txt and "经典毒奶" in ass_txt and "TS、肖恩常规报任务过麦" in ass_txt
    assert "SpeakerSpotlight" in ass_txt and "我保陆语绝对好人" in ass_txt


def test_web_api_endpoints():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/settings").status_code == 200
    assert client.get("/api/crew").status_code == 200
    skills = client.get("/api/skills").json()
    assert len(skills) == 4
    assets = client.get("/api/assets").json()
    assert set(assets["bgm"].keys()) == {"fastforward", "suspense", "comedy", "climax"}
    assert set(assets["sfx"].keys()) == {"whoosh", "ding", "slap", "clown", "boom"}


def test_strict_name_canonicalization_and_llm_proofread():
    from src.core.models import MatchVisionResult
    from src.pipeline.stage2_audio import (
        canonicalize_player_name,
        proofread_utterances_with_llm,
    )

    crew = _sample_test_crew()
    assert canonicalize_player_name("小 羊", crew) == "小羊"
    assert canonicalize_player_name("雪降Bushi S", crew) == "雪降Bushi"
    assert canonicalize_player_name("蒋行", crew) == "释行"

    meeting = MeetingWindow(
        meeting_index=1,
        start_sec=60.0,
        end_sec=180.0,
        reporter="小 羊",
        speaking_order=["小 羊", "蒋行", "阿力力", "结城 理", "雪降Bushi S"],
    )
    utts = [
        Utterance(
            start_sec=70.0,
            end_sec=76.0,
            abs_start_sec=70.0,
            abs_end_sec=76.0,
            text="我在隐形室和金贴库看见阿丽丽和节生里，桶心饼刚修店就拍进了",
        ),
        Utterance(
            start_sec=77.0,
            end_sec=82.0,
            abs_start_sec=77.0,
            abs_end_sec=82.0,
            text="那个录影在厨房刀人",
        ),
    ]
    fixed = correct_transcript_names_from_meetings(utts, [meeting], crew)
    assert meeting.reporter == "小羊"
    assert meeting.speaking_order == ["小羊", "释行", "阿力力", "结城 理", "雪降Bushi"]
    assert "引擎室" in fixed[0].text and "军械库" in fixed[0].text
    assert "阿力力" in fixed[0].text and "结城 理" in fixed[0].text
    assert "通讯兵" in fixed[0].text and "修电" in fixed[0].text and "拍警" in fixed[0].text

    class _FakeLLM:
        def is_configured(self, role: str) -> bool:
            return True

        def chat_json(self, role: str, system_prompt: str, user_prompt: str, temperature=None):
            return {
                "fixes": {
                    # Valid concise fix
                    "1": "那个陆语在厨房刀人",
                    # Overly long hallucination on index 0 -> must be rejected by length guard
                    "0": "这是一段被模型过度扩写和胡编乱造的超级长句子用来测试安全守卫是否会自动拦截掉异常校对结果防止字幕不同步" * 3,
                }
            }

    vision = MatchVisionResult(match_id="match_test", start_sec=0.0, end_sec=200.0, meetings=[meeting])
    proofed = proofread_utterances_with_llm(fixed, vision, crew, [], _FakeLLM(), batch_size=20)
    assert proofed[1].text == "那个陆语在厨房刀人"
    assert "过度扩写" not in proofed[0].text


def test_dense_fastforward_rolling_summary_beats_and_ass(tmp_path: Path):
    from src.core.models import MatchVisionResult
    from src.pipeline.stage3_director import _ensure_dense_fastforward_summaries
    from src.pipeline.stage4_render import generate_ass_subtitles

    settings = load_settings()
    settings.render.fastforward_summary_mode = "rolling"
    settings.render.max_fastforward_beat_out_sec = 4.0
    crew = load_crew_profile(settings)

    meeting = MeetingWindow(
        meeting_index=1,
        start_sec=10.0,
        end_sec=110.0,
        reporter="肖恩",
        speaking_order=["肖恩", "TouKa", "陆语", "阿力力"],
    )
    vision = MatchVisionResult(match_id="match_ff", start_sec=0.0, end_sec=120.0, meetings=[meeting])
    audio = MatchAudioResult(
        match_id="match_ff",
        utterances=[
            Utterance(start_sec=12.0, end_sec=32.0, abs_start_sec=12.0, abs_end_sec=32.0, speaker_name="肖恩", text="我在配电室和货仓做任务，没看到尸体"),
            Utterance(start_sec=34.0, end_sec=56.0, abs_start_sec=34.0, abs_end_sec=56.0, speaker_name="TouKa", text="我自报通讯兵，怀疑结城理在左边刀人"),
            Utterance(start_sec=58.0, end_sec=80.0, abs_start_sec=58.0, abs_end_sec=80.0, speaker_name="陆语", text="我在军械库摆手枪，没有作案时间"),
            Utterance(start_sec=82.0, end_sec=105.0, abs_start_sec=82.0, abs_end_sec=105.0, speaker_name="阿力力", text="我在引擎室下楼梯看见鸡腿来不及报"),
        ],
    )
    plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="快进滚动总结测试",
        segments=[
            ClipSegment(start_sec=10.0, end_sec=110.0, speed=5.0, mute=True, role="speedup", bgm_mood="fastforward"),
        ],
    )
    enriched = _ensure_dense_fastforward_summaries(plan, vision, audio, llm=None, settings=settings)
    beats = enriched.segments[0].summary_beats
    assert len(beats) >= 3
    assert beats[0].start_sec == 10.0 and beats[-1].end_sec == 110.0

    ass_path = tmp_path / "rolling.ass"
    generate_ass_subtitles(enriched, audio, crew, settings, ass_path)
    ass_txt = ass_path.read_text(encoding="utf-8")
    assert ass_txt.count("MeetingSummary") >= 4  # 1 style line + >=3 rolling dialogue lines
    assert "【快进总结｜肖恩】" in ass_txt
    assert "【快进总结｜TouKa】" in ass_txt


def test_pov_kill_and_witness_kill_never_fastforwarded():
    from src.core.models import MatchVisionResult, VisionEvent
    from src.pipeline.stage3_director import _clamp_clip_plan

    vision = MatchVisionResult(
        match_id="match_kill",
        start_sec=0.0,
        end_sec=120.0,
        events=[
            VisionEvent(
                timestamp_sec=40.0,
                abs_timestamp_sec=40.0,
                phase="action",
                event_type="pov_kill",
                priority="critical",
                description="【主视角刀人｜禁止快进】击杀按钮进入冷却",
                metadata={"protect_start_sec": 35.0, "protect_end_sec": 46.0},
            ),
            VisionEvent(
                timestamp_sec=85.0,
                abs_timestamp_sec=85.0,
                phase="action",
                event_type="witness_kill",
                priority="critical",
                description="【主视角目击刀人｜禁止快进】视野内出现新倒地尸体",
                metadata={"protect_start_sec": 80.0, "protect_end_sec": 91.0},
            ),
        ],
    )
    # Director aggressively tries to 6x fast-forward the entire 120s match
    raw_plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="刀人防快进测试",
        segments=[
            ClipSegment(start_sec=0.0, end_sec=120.0, speed=6.0, mute=True, role="speedup", bgm_mood="fastforward"),
        ],
    )
    clamped = _clamp_clip_plan(raw_plan, match_duration=120.0, vision=vision)
    segs = clamped.segments
    # Timeline must remain 100% continuous from 0.0 -> 120.0
    assert segs[0].start_sec == 0.0 and segs[-1].end_sec == 120.0
    for i in range(1, len(segs)):
        assert abs(segs[i].start_sec - segs[i - 1].end_sec) < 0.05

    # Both kill windows must be strictly 1.0x unmuted!
    pov_seg = next(s for s in segs if s.start_sec <= 40.0 <= s.end_sec)
    wit_seg = next(s for s in segs if s.start_sec <= 85.0 <= s.end_sec)
    assert pov_seg.speed == 1.0 and not pov_seg.mute and "主视角出刀" in pov_seg.badge_text
    assert wit_seg.speed == 1.0 and not wit_seg.mute and "目击刀人" in wit_seg.badge_text


def test_mid_meeting_death_refreshes_speaking_order_and_llm_alignment():
    from src.core.models import MatchVisionResult
    from src.pipeline.stage2_audio import refine_meeting_speakers_with_llm

    settings = load_settings()
    crew = load_crew_profile(settings)

    # Initial order: 陆语 -> 释行 -> TouKa -> 肖恩
    # At 35s, 释行 dies mid-meeting (UI refreshes to 陆语 -> TouKa -> 肖恩)
    meeting = MeetingWindow(
        meeting_index=1,
        start_sec=20.0,
        end_sec=90.0,
        reporter="陆语",
        speaking_order=["陆语", "释行", "TouKa", "肖恩"],
        order_snapshots=[
            {"timestamp_sec": 20.0, "speaking_order": ["陆语", "释行", "TouKa", "肖恩"], "reason": "meeting_start"},
            {"timestamp_sec": 35.0, "speaking_order": ["陆语", "TouKa", "肖恩"], "newly_dead": ["释行"], "reason": "post_mid_death_refresh"},
        ],
        mid_meeting_deaths=[{"timestamp_sec": 34.0, "victim": "释行"}],
    )
    utts = [
        Utterance(start_sec=22.0, end_sec=32.0, abs_start_sec=22.0, abs_end_sec=32.0, text="我在配电室看到尸体，过了"),
        # 释行 died at 34s -> next speaker MUST skip 释行 and bind to TouKa, then 肖恩!
        Utterance(start_sec=37.0, end_sec=46.0, abs_start_sec=37.0, abs_end_sec=46.0, text="刚才谁开枪把释行狙了，我先过吧"),
        Utterance(start_sec=48.0, end_sec=56.0, abs_start_sec=48.0, abs_end_sec=56.0, text="我觉得陆语在演，我过"),
    ]
    bound = bind_sequential_mic_speakers(utts, [meeting], crew, settings.audio.turn_pass_keywords)
    assert [u.speaker_name for u in bound] == ["陆语", "TouKa", "肖恩"]

    class _FakeSpeakerLLM:
        def is_configured(self, role: str) -> bool:
            return True

        def chat_json(self, role: str, system_prompt: str, user_prompt: str, temperature=None):
            return {
                "turns": [
                    # Invalid name on turn 0 -> ignored; valid turn 1 -> TouKa, turn 2 propagates to 肖恩
                    {"turn": 0, "speaker": "不存在的路人", "is_interjection": False},
                    {"turn": 1, "speaker": "TouKa", "is_interjection": False},
                ]
            }

    vision = MatchVisionResult(match_id="match_spk", start_sec=0.0, end_sec=100.0, meetings=[meeting])
    refined = refine_meeting_speakers_with_llm(bound, vision, crew, _FakeSpeakerLLM(), pass_keywords=settings.audio.turn_pass_keywords)
    assert [u.speaker_name for u in refined] == ["陆语", "TouKa", "肖恩"]

    # Also verify wrap-around from last row last player back to row 0 col 0 + brief interjection preserving main order
    wrap_meeting = MeetingWindow(
        meeting_index=2,
        start_sec=10.0,
        end_sec=120.0,
        reporter="陆语",
        speaking_order=["TS", "小羊", "鱼洞东", "陆语", "忘记骗人"],
    )
    wrap_utts = [
        Utterance(start_sec=12.0, end_sec=20.0, abs_start_sec=12.0, abs_end_sec=20.0, text="鱼洞东发言，我在上层，过了"),
        # Brief out-of-order interjection by 小羊 -> must NOT derail main order!
        Utterance(start_sec=21.0, end_sec=25.0, abs_start_sec=21.0, abs_end_sec=25.0, text="我是小羊，补充一句"),
        # Main order continues from 鱼洞东 -> 陆语 (and multi-sentence with 0s gap must stay 陆语!)
        Utterance(start_sec=26.0, end_sec=32.0, abs_start_sec=26.0, abs_end_sec=32.0, text="我脚程在下层医疗过，然后我是"),
        Utterance(start_sec=32.0, end_sec=38.0, abs_start_sec=32.0, abs_end_sec=38.0, text="往右边去过滤室拖地，过吧"),
        # Next: 忘记骗人 (last player in last row)
        Utterance(start_sec=40.0, end_sec=48.0, abs_start_sec=40.0, abs_end_sec=48.0, text="我在下层中间，过了"),
        # Wrap around from last player (忘记骗人) back to row 0 col 0 (TS)!
        Utterance(start_sec=50.0, end_sec=58.0, abs_start_sec=50.0, abs_end_sec=58.0, text="轮到我归票了"),
    ]
    wrap_bound = bind_sequential_mic_speakers(wrap_utts, [wrap_meeting], crew, settings.audio.turn_pass_keywords)
    assert [u.speaker_name for u in wrap_bound] == ["鱼洞东", "小羊", "陆语", "陆语", "忘记骗人", "TS"]


def test_v3_stage0_draft_and_summary_guard():
    from src.pipeline.stage0_segment import (
        _filter_false_openings_near_summaries,
        _find_role_draft_start_sec,
    )

    # Simulate match_03's real bug: true opening at 3176s, false Victory-flash "opening" at 4192s right before summary at 4195s
    reveals = [(3176.0, 3178.0, 0.25), (4192.0, 4193.0, 0.22)]
    summaries = [(4195.0, 4210.0)]
    clean_rev, clean_sum = _filter_false_openings_near_summaries(reveals, summaries)
    assert len(clean_rev) == 1 and clean_rev[0][0] == 3176.0
    assert clean_sum[0][0] == 4192.0 and clean_sum[0][1] >= 4210.0

    # Simulate Role Draft (轮抽) running 3140s..3172s before reveal at 3176s
    draft_hits = [float(t) for t in range(3140, 3173, 2)]
    snapped = _find_role_draft_start_sec(3176.0, min_bound_sec=2890.0, draft_hits=draft_hits)
    assert 3137.0 <= snapped <= 3140.0


def test_v3_16x_speedup_center_quotes_and_restrained_sfx(tmp_path: Path):
    from src.core.cache import CacheManager
    from src.core.models import HighlightQuote
    from src.pipeline.stage3_director import _clamp_clip_plan
    from src.pipeline.stage4_render import _select_rotated_asset, _smooth_bgm_moods

    # 1. Verify BGM/SFX rotation does not stay stuck on candidates[0]
    tracks = ["a.mp3", "b.mp3", "c.mp3"]
    picked = [_select_rotated_asset(tracks, "match_03:comedy", i) for i in range(3)]
    assert len(set(picked)) == 3

    # 2. Verify SFX filtering: no auto whoosh spam, no SFX inside muted speedup, cooldown respected
    raw_plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="V3 饭堂高倍速测试",
        segments=[
            ClipSegment(
                start_sec=0.0,
                end_sec=4.0,
                speed=1.0,
                mute=False,
                role="normal",
                bgm_mood="comedy",
                focus_speaker="陆语",
                highlight_quotes=[
                    HighlightQuote(start_sec=0.5, end_sec=3.5, speaker="陆语", text="我保阿力力绝对铁好人！", emphasis="punchline")
                ],
            ),
            ClipSegment(start_sec=4.0, end_sec=12.0, speed=16.0, mute=True, role="speedup", bgm_mood="fastforward"),
        ],
        sfx_cues=[
            SfxCue(timestamp_sec=2.0, sfx_type="clown", source="ai", reason="立Flag"),
            # Inside muted 16x fast-forward -> must be dropped!
            SfxCue(timestamp_sec=8.0, sfx_type="slap", source="ai", reason="快进段误打"),
        ],
    )
    clamped = _clamp_clip_plan(
        raw_plan,
        match_duration=12.0,
        sfx_cooldown_sec=15.0,
        max_speedup=16.0,
        enable_auto_whoosh=False,
        max_sfx_count=6,
        fastforward_summary_mode="minimal",
    )
    assert len(clamped.sfx_cues) == 1 and clamped.sfx_cues[0].sfx_type == "clown"
    assert clamped.segments[1].speed == 16.0

    # 3. Verify 16x muted speedup renders cleanly via FFmpeg anullsrc + V3 center quote ASS
    settings = load_settings()
    settings.paths.cache_dir = str(tmp_path / "cache")
    settings.paths.output_dir = str(tmp_path / "outputs")
    settings.render.width = 640
    settings.render.height = 360
    settings.render.fps = 15
    settings.render.normalize_loudness = False
    video_path = _make_synthetic_au_video(tmp_path / "v3_16x.mp4", settings)
    crew = load_crew_profile(settings)
    cache = CacheManager(settings, "v3_unit_test")
    match = MatchSegment(match_id="match_01", index=1, start_sec=0.0, end_sec=12.0, duration_sec=12.0)
    audio = MatchAudioResult(match_id="match_01", utterances=[])
    res = run_stage4_render(
        video_path, True, match, audio, MatchEDL(match_id="match_01", full_recap=clamped, short_clips=[]),
        cache, settings, crew, force=True,
    )
    assert Path(res.clips[0].output_path).stat().st_size > 1000
    ass_txt = Path(res.clips[0].subtitle_path).read_text(encoding="utf-8")
    assert "CenterPunchline" in ass_txt and "我保阿力力绝对铁好人" in ass_txt
    assert "SpeakerSpotlight" in ass_txt and "陆语 发言中" in ass_txt
    assert "【快进总结】" not in ass_txt


def test_v31_smart_dual_and_merged_speedup_summaries(tmp_path: Path):
    from src.core.models import HighlightQuote, MatchVisionResult
    from src.pipeline.stage3_director import _clamp_clip_plan, _ensure_dense_fastforward_summaries
    from src.pipeline.stage4_render import generate_ass_subtitles

    settings = load_settings()
    crew = load_crew_profile(settings)
    meeting = MeetingWindow(
        meeting_index=1,
        start_sec=0.0,
        end_sec=200.0,
        reporter="结城 理",
        speaking_order=["结城 理", "小羊", "陆语"],
    )
    vision = MatchVisionResult(match_id="m31", start_sec=0.0, end_sec=200.0, meetings=[meeting])
    audio = MatchAudioResult(
        match_id="m31",
        utterances=[
            # Inside 1.0x normal segment [0..8]: first 4s normal speech, last 3s overlaps punchline quote!
            Utterance(start_sec=0.5, end_sec=4.0, abs_start_sec=0.5, abs_end_sec=4.0, speaker_name="结城 理", text="我在下层大厅准备去过滤室"),
            Utterance(start_sec=4.8, end_sec=7.5, abs_start_sec=4.8, abs_end_sec=7.5, speaker_name="结城 理", text="我肯定聊不出什么信息"),
            # Inside long 16x fast-forward [8..200] (12s output across 3 merged speedup blocks!)
            Utterance(start_sec=20.0, end_sec=60.0, abs_start_sec=20.0, abs_end_sec=60.0, speaker_name="小羊", text="我在配电室守电没做任务"),
            Utterance(start_sec=110.0, end_sec=160.0, abs_start_sec=110.0, abs_end_sec=160.0, speaker_name="陆语", text="我在上层中庭看到鱼洞东"),
        ],
    )
    raw_plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="V3.1 互斥双轨与合并快进测试",
        segments=[
            ClipSegment(
                start_sec=0.0,
                end_sec=8.0,
                speed=1.0,
                mute=False,
                role="normal",
                bgm_mood="suspense",
                focus_speaker="结城 理",
                highlight_quotes=[
                    HighlightQuote(start_sec=4.8, end_sec=7.5, speaker="结城 理", text="我肯定聊不出什么信息", emphasis="punchline")
                ],
            ),
            # 3 adjacent back-to-back 16x fast-forward blocks with empty summaries -> must merge & get smart summaries!
            ClipSegment(start_sec=8.0, end_sec=72.0, speed=16.0, mute=True, role="speedup", bgm_mood="fastforward"),
            ClipSegment(start_sec=72.0, end_sec=136.0, speed=16.0, mute=True, role="speedup", bgm_mood="fastforward"),
            ClipSegment(start_sec=136.0, end_sec=200.0, speed=16.0, mute=True, role="speedup", bgm_mood="fastforward"),
        ],
    )
    clamped = _clamp_clip_plan(
        raw_plan,
        match_duration=200.0,
        vision=vision,
        audio=audio,
        fastforward_summary_mode="smart",
    )
    # The 3 adjacent 16x blocks must merge into 1 continuous speedup block [8.0..200.0]
    assert len(clamped.segments) == 2
    assert clamped.segments[1].start_sec == 8.0 and clamped.segments[1].end_sec == 200.0

    enriched = _ensure_dense_fastforward_summaries(clamped, vision, audio, llm=None, settings=settings)
    assert len(enriched.segments[1].summary_beats) >= 2

    ass_path = tmp_path / "v31.ass"
    generate_ass_subtitles(enriched, audio, crew, settings, ass_path)
    ass_txt = ass_path.read_text(encoding="utf-8")
    # 1. smart_dual: first 4s gets clean bottom Default subtitle; last 3s gets CenterPunchline ONLY (no duplicate Default!)
    assert "Default,结城 理,0,0,0,,我在下层大厅准备去过滤室" in ass_txt
    assert "CenterPunchline,结城 理" in ass_txt and "我肯定聊不出什么信息" in ass_txt
    assert "Default,结城 理,0,0,0,,我肯定聊不出什么信息" not in ass_txt
    # 2. smart fast-forward summaries rendered with sleek ⏩ prefix (no blank 12s BGM!)
    assert "⏩ 小羊：" in ass_txt and "⏩ 陆语：" in ass_txt


def test_stage3_edl_sanitization_and_downstream_cache_invalidation(tmp_path: Path):
    from src.core.cache import CacheManager
    from src.pipeline.orchestrator import _invalidate_downstream_cache
    from src.pipeline.stage3_director import _sanitize_raw_edl

    # 1. Dirty LLM output with nulls and out-of-enum emphasis/mood/sfx must sanitize cleanly without crashing
    dirty = {
        "full_recap": {
            "clip_id": None,
            "title": None,
            "segments": [
                {
                    "start_sec": 0.0,
                    "end_sec": 10.0,
                    "speed": None,
                    "mute": False,
                    "role": "invalid_role",
                    "bgm_mood": "tension",
                    "focus_speaker": None,
                    "summary_text": None,
                    "highlight_quotes": [
                        {"start_sec": 1.0, "end_sec": 4.0, "speaker": None, "text": "我要是狼直接自爆", "emphasis": "flag"}
                    ],
                }
            ],
            "sfx_cues": [
                {"timestamp_sec": 2.0, "sfx_type": "gunshot", "source": "ai"},
                {"timestamp_sec": 5.0, "sfx_type": "clown", "source": None},
            ],
            "callouts": [{"start_sec": 2.0, "duration_sec": None, "text": "经典毒奶", "style": "unknown"}],
        },
        "short_clips": None,
    }
    edl = MatchEDL.model_validate(_sanitize_raw_edl(dirty, "match_99"))
    assert edl.full_recap.segments[0].bgm_mood == "suspense"
    assert edl.full_recap.segments[0].highlight_quotes[0].emphasis == "punchline"
    assert len(edl.full_recap.sfx_cues) == 1 and edl.full_recap.sfx_cues[0].sfx_type == "clown"

    # 2. Downstream cache invalidation from Stage 3 must remove stale edl.json & render_result.json
    settings = load_settings()
    settings.paths.cache_dir = str(tmp_path / "cache")
    cache = CacheManager(settings, "inv_test")
    for rel in ("match_01/vision_events.json", "match_01/transcript.json", "match_01/story_graph.json", "match_01/edl.json", "match_01/render_result.json"):
        cache.save_text(rel, "{}")
    _invalidate_downstream_cache(cache, "match_01", from_stage=3)
    assert (cache.root / "match_01/vision_events.json").exists()
    assert (cache.root / "match_01/transcript.json").exists()
    assert not (cache.root / "match_01/story_graph.json").exists()
    assert not (cache.root / "match_01/edl.json").exists()
    assert not (cache.root / "match_01/render_result.json").exists()


def test_v4_asr_quote_sfx_snapping_and_phase_continuous_bgm():
    from src.core.models import HighlightQuote
    from src.pipeline.stage3_director import _snap_highlight_quote_to_asr, _snap_sfx_to_asr_end
    from src.pipeline.stage4_render import _smooth_bgm_moods

    audio = MatchAudioResult(
        match_id="m_snap",
        utterances=[
            Utterance(start_sec=12.4, end_sec=15.8, abs_start_sec=12.4, abs_end_sec=15.8, speaker_name="肖恩", text="我用生命保陆语绝对是个铁好人"),
        ],
    )
    # 1. Quote with drifted LLM timestamps [10.0, 12.0] must snap strictly to real ASR [12.4, 15.8]
    q = HighlightQuote(start_sec=10.0, end_sec=12.0, speaker="肖恩", text="用生命保陆语铁好人", emphasis="punchline")
    snapped_q = _snap_highlight_quote_to_asr(q, seg_s=10.0, seg_e=20.0, audio=audio)
    assert snapped_q.start_sec == 12.4 and snapped_q.end_sec == 15.8

    # 2. Dialogue SFX placed mid-sentence (13.0s) must snap to exact end of punchline sentence (15.7s)
    cue = SfxCue(timestamp_sec=13.0, sfx_type="clown", source="ai", anchor_text="保陆语绝对是个铁好人", reason="毒奶")
    snapped_cue = _snap_sfx_to_asr_end(cue, audio=audio, match_duration=60.0)
    assert snapped_cue.timestamp_sec == 15.7

    # 3. Short (<6s) fast-forward inside a suspense meeting must keep suspense BGM (no jarring track chop!)
    tmap = [
        (ClipSegment(start_sec=0.0, end_sec=15.0, speed=1.0, mute=False, role="normal", bgm_mood="suspense"), 0.0, 15.0),
        (ClipSegment(start_sec=15.0, end_sec=51.0, speed=12.0, mute=True, role="speedup", bgm_mood="fastforward"), 15.0, 18.0),
        (ClipSegment(start_sec=51.0, end_sec=70.0, speed=1.0, mute=False, role="normal", bgm_mood="suspense"), 18.0, 37.0),
    ]
    assert _smooth_bgm_moods(tmap) == ["suspense", "suspense", "suspense"]


def test_distribution_readiness_device_freemic_and_sanitized_zip(tmp_path: Path):
    import zipfile
    from scripts.build_release import build_release_zip
    from src.pipeline.stage2_audio import _resolve_asr_device

    # 1. ASR device resolver always returns a valid torch device string
    assert _resolve_asr_device("cpu") == "cpu"
    assert _resolve_asr_device("auto") in ("cuda:0", "cpu")

    # 2. Free-mic mode skips forced sequential rotation and only snaps explicit self-intros
    settings = load_settings()
    crew = load_crew_profile(settings).model_copy(update={"speaking_mode": "free_mic"})
    m = MeetingWindow(meeting_index=1, start_sec=10.0, end_sec=80.0, reporter="陆语", speaking_order=["陆语", "肖恩", "TouKa"])
    utts = [
        Utterance(start_sec=12.0, end_sec=18.0, abs_start_sec=12.0, abs_end_sec=18.0, text="这里没报名字，过了"),
        Utterance(start_sec=20.0, end_sec=26.0, abs_start_sec=20.0, abs_end_sec=26.0, text="这里是肖恩，我在医疗室"),
    ]
    bound = bind_sequential_mic_speakers(utts, [m], crew, settings.audio.turn_pass_keywords)
    assert bound[0].speaker_name == "未知玩家"
    assert bound[1].speaker_name == "肖恩"

    # 3. Release builder generates a clean sanitized zip in tmp_path with zero leaked API keys
    zpath = build_release_zip(out_dir=tmp_path, version="v1.0-test", keep_crew=False, include_venv=False)
    assert zpath.exists()
    with zipfile.ZipFile(zpath, "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("config/settings.yaml") for n in names)
        assert any(n.endswith("config/crew_profile.yaml") for n in names)
        assert any(n.endswith("使用说明书.md") for n in names)
        assert any(n.endswith("启动剪辑师.bat") for n in names)
        settings_entry = next(n for n in names if n.endswith("config/settings.yaml"))
        settings_body = zf.read(settings_entry).decode("utf-8")
        assert "sk-" not in settings_body
        assert "device: auto" in settings_body


def test_v5_pause_valley_split_and_trailing_pass_fix():
    import numpy as np
    from src.pipeline.stage2_audio import (
        _split_long_segment_at_pause,
        normalize_trailing_pass_phrases,
    )

    # 1. Pause-valley splitter finds the quiet valley at ~7.2s instead of hard-chopping mid-speech
    sr = 16000
    samples = np.ones(sr * 14, dtype=np.float32) * 0.25
    # Insert a 300ms silence valley around 7.2s
    samples[int(sr * 7.05) : int(sr * 7.35)] = 0.001
    segs = _split_long_segment_at_pause(samples, sr, 0, 14000, target_ms=7500, max_ms=10500)
    assert len(segs) == 2
    # First segment end should land near the 7.2s valley (+80ms pad -> ~7130..7430ms)
    assert 7000 <= segs[0][1] <= 7500

    # 2. Trailing "过了" homophone normalization + glued pass punctuation + false-positive guards
    settings = load_settings()
    crew = load_crew_profile(settings)
    m = MeetingWindow(meeting_index=1, start_sec=10.0, end_sec=120.0, reporter="陆语", speaking_order=["陆语", "TouKa"])
    utts = [
        Utterance(start_sec=12.0, end_sec=16.0, abs_start_sec=12.0, abs_end_sec=16.0, text="我去郭律师那边拖地去了，副电室有鸡腿，先过来。"),
        Utterance(start_sec=17.0, end_sec=20.0, abs_start_sec=17.0, abs_end_sec=20.0, text="右下角偏中间的位置过吧。"),
        Utterance(start_sec=21.0, end_sec=23.0, abs_start_sec=21.0, abs_end_sec=23.0, text="我看到陆语从配电室走过来。"),
        Utterance(start_sec=24.0, end_sec=26.0, abs_start_sec=24.0, abs_end_sec=26.0, text="时间不够了，快投票。"),
        Utterance(start_sec=27.0, end_sec=28.0, abs_start_sec=27.0, abs_end_sec=28.0, text="锅了"),
    ]
    utts = correct_transcript_names_from_meetings(utts, [m], crew)
    utts = normalize_trailing_pass_phrases(utts, [m])
    assert "锅炉室" in utts[0].text and "配电室" in utts[0].text
    assert utts[0].text.endswith("先过了。")
    assert utts[1].text.endswith("位置，过吧。")
    # Valid Chinese phrases must NOT be mangled
    assert utts[2].text.endswith("走过来。")
    assert "不够了" in utts[3].text
    # Standalone typo -> 过了。
    assert utts[4].text == "过了。"


def test_v5_red_x_dead_cell_guard():
    import numpy as np
    from src.pipeline.stage1_vision import _find_alive_red_x_jump

    # Create a 500x300 meeting grid (5 rows x 3 cols -> each cell is 100x100)
    prev_grid = np.full((500, 300, 3), 120, dtype=np.uint8)
    players = [
        MeetingPlayerSlot(grid_index=0, row=0, col=0, name="TouKa", alive=True),
        MeetingPlayerSlot(grid_index=1, row=0, col=1, name="小羊", alive=False),  # already dead (red-X)
    ]

    # Case 1: Red flash inside ALREADY DEAD cell (0, 1) -> must be ignored!
    grid_dead_flash = prev_grid.copy()
    grid_dead_flash[10:90, 110:190] = (10, 10, 230)  # BGR red in cell (0, 1)
    assert _find_alive_red_x_jump(grid_dead_flash, prev_grid, players) is None

    # Case 2: Red flash inside EMPTY cell (2, 2) -> must be ignored!
    grid_empty_flash = prev_grid.copy()
    grid_empty_flash[210:290, 210:290] = (10, 10, 230)
    assert _find_alive_red_x_jump(grid_empty_flash, prev_grid, players) is None

    # Case 3: Red flash inside ALIVE cell (0, 0) -> must be detected!
    grid_alive_flash = prev_grid.copy()
    grid_alive_flash[10:90, 10:90] = (10, 10, 230)
    hit = _find_alive_red_x_jump(grid_alive_flash, prev_grid, players)
    assert hit is not None and hit[0] == 0 and hit[1] == 0


def test_v5_editing_style_presets_and_flashback_clamp():
    from src.core.models import MatchVisionResult, StoryGraph, ZoomEffectWindow
    from src.pipeline.stage3_director import (
        EDITING_STYLE_PRESETS,
        _clamp_clip_plan,
        build_style_director_prompt,
        resolve_editing_style,
    )

    assert {"auto", "review_commentary", "detective_logic", "impostor_mastermind", "comedy_canteen", "fast_highlight"}.issubset(
        EDITING_STYLE_PRESETS.keys()
    )
    vis_imp = MatchVisionResult(match_id="m1", start_sec=0.0, end_sec=300.0, pov_role="纵火狂", pov_faction="中立")
    assert resolve_editing_style("auto", vision=vis_imp) == "impostor_mastermind"
    assert resolve_editing_style("review_commentary", vision=vis_imp) == "review_commentary"

    p_review = build_style_director_prompt("review_commentary")
    p_detective = build_style_director_prompt("detective_logic")
    assert "开启上帝视角" in p_review and "info_gap" in p_review
    assert "保持悬念" in p_detective

    # Flashback placed after payoff at 80s (pointing back to 15s) must STAY after 80s (not sorted to start!)
    plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="测试闪回与慢放",
        segments=[
            ClipSegment(start_sec=10.0, end_sec=25.0, speed=1.0, role="normal"),
            ClipSegment(start_sec=40.0, end_sec=42.5, speed=0.5, role="slowmo"),
            ClipSegment(start_sec=75.0, end_sec=85.0, speed=1.0, role="payoff"),
            ClipSegment(start_sec=14.0, end_sec=16.5, speed=1.0, role="flashback", badge_text="⏪ 几分钟前"),
        ],
        bw_windows=[BwEffectWindow(start_sec=78.0, end_sec=79.2, freeze_sec=0.9, vignette=True)],
        zoom_windows=[ZoomEffectWindow(start_sec=40.0, end_sec=42.0, scale=1.16, mode="smooth_in")],
    )
    clamped = _clamp_clip_plan(plan, match_duration=100.0)
    roles = [s.role for s in clamped.segments]
    assert "flashback" in roles and "slowmo" in roles
    fb_idx = roles.index("flashback")
    payoff_idx = roles.index("payoff")
    assert fb_idx > payoff_idx  # Flashback remains anchored right after payoff!
    assert clamped.bw_windows[0].freeze_sec == 0.9
    assert clamped.zoom_windows[0].scale == 1.16


def test_v5_stage4_render_flashback_freeze_zoom_slowmo_and_token_wrap(tmp_path: Path):
    from src.core.cache import CacheManager
    from src.core.models import MatchVisionResult, VisionEvent, ZoomEffectWindow
    from src.pipeline.stage4_render import _split_subtitle_chunks

    # 1. Token-safe balanced subtitle wrapping never splits protected names/rooms and avoids orphan 2-char tail
    chunks = _split_subtitle_chunks(
        "志猛叔叔刚才从配电室直接走去下层中庭然后就过了",
        max_chars=16,
        protected_terms=["志猛叔叔", "配电室", "下层中庭"],
    )
    assert all("志猛" not in c or "志猛叔叔" in c for c in chunks)
    assert all(len(c) >= 4 for c in chunks)

    # 2. Full FFmpeg render with flashback + slowmo + freeze_sec + zoom_windows + info_gap + chapter banners
    settings = load_settings()
    settings.paths.cache_dir = str(tmp_path / "cache")
    settings.paths.output_dir = str(tmp_path / "outputs")
    settings.render.width = 640
    settings.render.height = 360
    settings.render.fps = 15
    crew = load_crew_profile(settings)

    vid_path = _make_synthetic_au_video(tmp_path / "v5_fx_test.mp4", settings)
    cache = CacheManager(settings, "v5_fx_vid")
    match = MatchSegment(match_id="match_01", index=1, start_sec=0.0, end_sec=12.0, duration_sec=12.0)
    vision = MatchVisionResult(
        match_id="match_01",
        start_sec=0.0,
        end_sec=12.0,
        meetings=[MeetingWindow(meeting_index=1, start_sec=5.0, end_sec=11.0, reporter="陆语")],
        events=[VisionEvent(timestamp_sec=10.5, abs_timestamp_sec=10.5, phase="ending", event_type="match_end_summary")],
    )
    audio = MatchAudioResult(
        match_id="match_01",
        utterances=[
            Utterance(start_sec=1.0, end_sec=3.5, abs_start_sec=1.0, abs_end_sec=3.5, speaker_name="陆语", text="我保志猛叔叔铁好人，过了。"),
            Utterance(start_sec=5.5, end_sec=9.0, abs_start_sec=5.5, abs_end_sec=9.0, speaker_name="肖恩", text="他刚在配电室出刀被我撞见了！"),
        ],
    )
    edl = MatchEDL(
        match_id="match_01",
        full_recap=ClipPlan(
            clip_id="full_recap",
            clip_type="full_recap",
            title="V5全特效集成测试",
            editing_style="review_commentary",
            segments=[
                ClipSegment(start_sec=0.5, end_sec=2.5, speed=0.5, mute=False, role="slowmo", bgm_mood="climax"),
                ClipSegment(start_sec=2.5, end_sec=5.0, speed=2.0, mute=True, role="speedup", bgm_mood="fastforward"),
                ClipSegment(start_sec=5.0, end_sec=9.5, speed=1.0, mute=False, role="normal", bgm_mood="suspense"),
                ClipSegment(start_sec=1.0, end_sec=2.8, speed=1.0, mute=False, role="flashback", badge_text="⏪ 经典毒奶回顾"),
                ClipSegment(start_sec=9.5, end_sec=11.5, speed=1.0, mute=False, role="payoff", bgm_mood="comedy"),
            ],
            callouts=[PunchlineCallout(start_sec=5.5, duration_sec=2.0, text="🔍 上帝视角：陆语刚保了真凶", style="info_gap")],
            bw_windows=[BwEffectWindow(start_sec=7.0, end_sec=8.2, freeze_sec=0.8, vignette=True, reason="戏剧定格")],
            zoom_windows=[ZoomEffectWindow(start_sec=5.5, end_sec=6.8, scale=1.12, mode="smooth_in", reason="推镜")],
        ),
        short_clips=[],
    )
    res = run_stage4_render(
        video_path=vid_path,
        has_audio=True,
        match=match,
        audio=audio,
        edl=edl,
        cache=cache,
        settings=settings,
        crew=crew,
        force=True,
        vision=vision,
    )
    assert len(res.clips) == 1
    out_mp4 = Path(res.clips[0].output_path)
    out_ass = Path(res.clips[0].subtitle_path)
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    ass_text = out_ass.read_text(encoding="utf-8")
    assert "FlashbackBanner" in ass_text
    assert "CalloutInfoGap" in ass_text
    assert "ChapterBanner" in ass_text
    assert "高光慢放" in ass_text


def test_web_workbench_v5_static_and_audition_api():
    client = TestClient(app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "/static/styles.css" in r_index.text
    assert "/static/app.js" in r_index.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200 and "--bg-canvas" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200 and "renderEdlTimelineInspector" in r_js.text

    r_crew = client.get("/api/crew")
    assert r_crew.status_code == 200
    crew_json = r_crew.json()
    assert "parsed" in crew_json and crew_json["parsed"] is not None

    # Asset audio audition endpoint returns 200 for existing BGM and blocks path traversal
    r_bgm = client.get("/api/assets/file/bgm/suspense/Sneaky_Snitch.mp3")
    assert r_bgm.status_code == 200
    r_bad = client.get("/api/assets/file/bgm/suspense/../../config/settings.yaml")
    assert r_bad.status_code in (400, 403, 404)


def test_v6_official_tou_roles_map_topology_and_pov_backfill():
    from src.core.models import EndSummaryPlayer, MatchEndSummary, MatchVisionResult
    from src.pipeline.stage3_director import _resolve_pov_identity, build_unified_timeline_log

    settings = load_settings()
    crew = load_crew_profile(settings)
    loader = SkillLoader(settings, crew)

    # 1. Official 116-role TOU-Edited library loads key Mod roles with accurate mechanics
    all_roles = {r.name: r for r in loader.load_all_roles()}
    assert len(all_roles) >= 100
    for key_role in ("狼之主", "赌徒", "牧师", "摄梦人", "纵火狂", "通信兵", "打工仔"):
        assert key_role in all_roles
    assert "冷却" in all_roles["赌徒"].mechanics

    # 2. Map topology injects Submerged / Airship vents & devices cleanly
    sub_md = loader.build_map_topology_md("潜水艇（Submerged）")
    assert "镇流器房" in sub_md and "垂直跨层管道" in sub_md
    air_md = loader.build_map_topology_md("Airship")
    assert "单向移动平台" in air_md and "档案室" in air_md

    # 3. Video-driven POV detection (works for ANY player's recording, never hardcoded to crew.players[0]!)
    # Path A: Visual center-character ID detected as "TouKa" -> backfills role from end_summary
    vis_a = MatchVisionResult(
        match_id="m_pov_a",
        start_sec=0.0,
        end_sec=300.0,
        pov_player="TouKa",
        pov_role="未知",
        pov_faction="未知",
        end_summary=MatchEndSummary(
            winner_banner="胜利",
            players=[
                EndSummaryPlayer(name="释行", role="船员", fate="存活"),
                EndSummaryPlayer(name="TouKa", role="纵火狂", fate="存活"),
            ],
        ),
    )
    pov_name_a, pov_role_a, _ = _resolve_pov_identity(vis_a, crew)
    assert pov_name_a == "TouKa" and pov_role_a == "纵火狂"

    # Path B: Visual pov_player empty, but opening role "牧师" uniquely matches "小羊" in end_summary
    vis_b = MatchVisionResult(
        match_id="m_pov_b",
        start_sec=0.0,
        end_sec=300.0,
        pov_player="",
        pov_role="牧师",
        pov_faction="船员",
        end_summary=MatchEndSummary(
            winner_banner="胜利",
            players=[
                EndSummaryPlayer(name="释行", role="船员", fate="存活"),
                EndSummaryPlayer(name="小羊", role="牧师", fate="存活"),
            ],
        ),
    )
    pov_name_b, pov_role_b, _ = _resolve_pov_identity(vis_b, crew)
    assert pov_name_b == "小羊" and pov_role_b == "牧师"
    log = build_unified_timeline_log(
        MatchSegment(match_id="m_pov_b", index=1, start_sec=0.0, end_sec=300.0, duration_sec=300.0),
        vis_b,
        MatchAudioResult(match_id="m_pov_b"),
        crew=crew,
    )
    assert "小羊（由录屏画面自动识别的主视角" in log and "牧师" in log


def test_v6_auto_register_new_players_silent_append(tmp_path: Path):
    from src.core.config import CrewProfile, PlayerProfile, load_crew_profile, save_crew_profile
    from src.core.models import EndSummaryPlayer, MatchEndSummary, MatchVisionResult
    from src.pipeline.stage2_audio import auto_register_new_players

    settings = load_settings()
    tmp_crew_path = tmp_path / "crew_profile.yaml"
    settings.paths.crew_profile = str(tmp_crew_path)

    crew = CrewProfile(
        players=[
            PlayerProfile(game_id="陆语", aliases=["陆羽"], color="紫", subtitle_hex="&H00FF88DD"),
            PlayerProfile(game_id="TouKa", aliases=["托卡"], color="红", subtitle_hex="&H006666FF"),
        ]
    )
    save_crew_profile(crew, settings)

    vision = MatchVisionResult(
        match_id="m_new",
        start_sec=0.0,
        end_sec=300.0,
        end_summary=MatchEndSummary(
            winner_banner="胜利",
            players=[
                EndSummaryPlayer(name="陆羽", role="神谕者", fate="存活"),       # alias of 陆语 -> must NOT duplicate
                EndSummaryPlayer(name="星野爱", role="纵火狂", fate="存活"),      # genuinely new -> must append
                EndSummaryPlayer(name="玩家1", role="船员", fate="存活"),         # placeholder -> must reject
                EndSummaryPlayer(name="12345", role="船员", fate="存活"),         # digits only -> must reject
            ],
        ),
        meetings=[
            MeetingWindow(
                meeting_index=1,
                start_sec=30.0,
                end_sec=90.0,
                players=[
                    MeetingPlayerSlot(grid_index=0, row=0, col=0, name="星野爱", color="青色", alive=True),
                    MeetingPlayerSlot(grid_index=1, row=0, col=1, name="阿橘", color="橙色", alive=True),
                ],
            ),
            MeetingWindow(
                meeting_index=2,
                start_sec=140.0,
                end_sec=200.0,
                players=[
                    MeetingPlayerSlot(grid_index=0, row=0, col=0, name="阿橘", color="橙色", alive=True),
                ],
            ),
        ],
    )

    added = auto_register_new_players(vision, crew, settings=settings, persist=True)
    assert set(added) == {"星野爱", "阿橘"}

    reloaded = load_crew_profile(settings)
    by_id = {p.game_id: p for p in reloaded.players}
    assert set(by_id.keys()) == {"陆语", "TouKa", "星野爱", "阿橘"}
    assert by_id["星野爱"].color == "青色"
    assert by_id["星野爱"].notes == "自动发现成员"
    assert by_id["阿橘"].color == "橙色"


def test_v6_job_auto_retry_on_failure(tmp_path: Path, monkeypatch):
    import time
    from src.core.cache import CacheManager
    from src.core.models import MatchIndexFile, VideoInfo
    import src.web.app as web_app

    settings = load_settings()
    settings.paths.cache_dir = str(tmp_path / "cache")
    settings.web.job_auto_retry = True
    settings.web.job_retry_interval_sec = 1
    settings.web.job_max_retries = 2

    vid_id = "retry_test_vid"
    cache = CacheManager(settings, vid_id)
    idx = MatchIndexFile(
        video=VideoInfo(path=str(tmp_path / "dummy.mp4"), video_id=vid_id, duration_sec=60.0, width=640, height=360, fps=30.0),
        matches=[MatchSegment(match_id="match_01", index=1, start_sec=0.0, end_sec=60.0, duration_sec=60.0)],
    )
    cache.save_model("matches.json", idx)

    call_log = []

    def _flaky_pipeline(**kwargs):
        call_log.append((kwargs["from_stage"], kwargs["force_from_stage"]))
        if len(call_log) == 1:
            raise RuntimeError("模拟网络超时 502")
        return {}

    monkeypatch.setattr(web_app, "load_settings", lambda: settings)
    monkeypatch.setattr(web_app, "run_match_pipeline", _flaky_pipeline)

    client = TestClient(app)
    resp = client.post(
        f"/api/videos/{vid_id}/matches/run",
        json={"match_ids": ["match_01"], "from_stage": 3, "force": True},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    # Wait up to 6s for 1s retry countdown + second attempt to succeed
    final_job = {}
    for _ in range(30):
        final_job = client.get(f"/api/jobs/{job_id}").json()
        if final_job.get("status") in ("done", "error", "cancelled"):
            break
        time.sleep(0.2)

    assert final_job["status"] == "done"
    assert final_job["result"]["attempts"] == 2
    # Attempt 1 honored (from_stage=3, force=True); Attempt 2 auto-resumed from cache (from_stage=1, force=False)!
    assert call_log == [(3, True), (1, False)]


def test_v6_setup_wizard_hardware_recommendation_and_release_bundle(tmp_path: Path):
    import zipfile
    from scripts.build_release import build_release_zip
    from scripts.setup_wizard import HardwareProfile, recommend_profile

    # 1. NVIDIA GPU >=4GB + >=8GB free disk -> recommends 'gpu'
    hw_gpu = HardwareProfile("Windows", "AMD64", 12, 32.0, 50.0, True, "RTX 4070", 12.0, True, False, False)
    assert recommend_profile(hw_gpu)[0] == "gpu"

    # 2. NVIDIA GPU but low disk (<8GB) -> gracefully recommends 'lite'
    hw_low_disk = HardwareProfile("Windows", "AMD64", 12, 32.0, 3.5, True, "RTX 4070", 12.0, True, False, False)
    assert recommend_profile(hw_low_disk)[0] == "lite"

    # 3. No NVIDIA GPU + strong CPU/RAM/disk -> recommends 'cpu'
    hw_cpu = HardwareProfile("Darwin", "arm64", 10, 16.0, 40.0, False, "", 0.0, True, False, False)
    assert recommend_profile(hw_cpu)[0] == "cpu"

    # 4. Compact laptop -> recommends 'lite'
    hw_lite = HardwareProfile("Windows", "AMD64", 4, 8.0, 10.0, False, "", 0.0, False, False, False)
    assert recommend_profile(hw_lite)[0] == "lite"

    # 5. Release ZIP bundles setup_wizard.py, 配置环境.bat, start.sh, LICENSE, and workbench screenshot
    zpath = build_release_zip(out_dir=tmp_path, version="v1.0-oss", keep_crew=False, include_venv=False)
    with zipfile.ZipFile(zpath, "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("scripts/setup_wizard.py") for n in names)
        assert any(n.endswith("配置环境.bat") for n in names)
        assert any(n.endswith("start.sh") for n in names)
        assert any(n.endswith("LICENSE") for n in names)
        assert any(n.endswith("docs/screenshots/au_studio_workbench.png") for n in names)


def test_v7_error_diagnostics_classification():
    from src.core.diagnostics import diagnose_exception

    cases = [
        ("Error code: 401 - invalid_api_key", "API_AUTH_ERROR", "settings"),
        ("Error code: 429 - Rate limit reached", "API_RATE_OR_QUOTA", "settings"),
        ("Error code: 404 - model_not_found for v1/chat/completions", "MODEL_NOT_FOUND", "settings"),
        ("ConnectError: timed out connecting to api.deepseek.com", "NETWORK_TIMEOUT", "settings"),
        ("ModuleNotFoundError: No module named 'funasr'", "MISSING_FUNASR", "settings"),
        ("RuntimeError: CUDA out of memory", "CUDA_OOM", "settings"),
        ("FFmpeg 渲染失败: Error while filtering: Cannot allocate memory (-12)", "FFMPEG_OOM", "settings"),
        ("无法打开视频: D:/missing.mp4", "FILE_ACCESS_ERROR", "workspace"),
        ("JSONDecodeError: Expecting value", "LLM_JSON_ERROR", "settings"),
    ]
    for raw, exp_code, exp_tab in cases:
        d = diagnose_exception(raw)
        assert d["code"] == exp_code
        assert d["action_tab"] == exp_tab
        assert len(d["suggestions"]) >= 2


def test_v7_github_updater_semver_and_safe_zip_apply(tmp_path: Path, monkeypatch):
    import zipfile
    import src.core.updater as updater_mod
    from src.core.updater import apply_zip_update_from_archive, check_for_updates, is_newer_version

    assert is_newer_version("1.1.0", "1.0.0") is True
    assert is_newer_version("v1.0.1", "1.0.0") is True
    assert is_newer_version("1.0.0", "1.0.0") is False
    assert is_newer_version("0.9.9", "1.0.0") is False

    # Unconfigured repo returns configured=False cleanly without throwing
    monkeypatch.setattr(updater_mod, "DEFAULT_GITHUB_REPO", "")
    s = load_settings()
    s.web.github_repo = ""
    info = check_for_updates(s)
    assert info["configured"] is False and info["has_update"] is False

    # Safe ZIP overlay must update src/ code while 100% preserving user config/settings.yaml & crew_profile.yaml!
    target = tmp_path / "app_root"
    (target / "config").mkdir(parents=True)
    (target / "src").mkdir(parents=True)
    (target / "config" / "settings.yaml").write_text("my_secret_key: sk-keep-me", encoding="utf-8")
    (target / "config" / "crew_profile.yaml").write_text("players: [my_crew]", encoding="utf-8")
    (target / "src" / "hello.py").write_text("VERSION = '1.0.0'", encoding="utf-8")

    update_zip = tmp_path / "release_v1.1.0.zip"
    with zipfile.ZipFile(update_zip, "w") as zf:
        zf.writestr("AU-Studio-v1.1.0/src/hello.py", "VERSION = '1.1.0'")
        zf.writestr("AU-Studio-v1.1.0/config/settings.yaml", "my_secret_key: OVERWRITTEN_BAD")
        zf.writestr("AU-Studio-v1.1.0/config/crew_profile.yaml", "players: [OVERWRITTEN_BAD]")
        zf.writestr("AU-Studio-v1.1.0/config/settings.example.yaml", "example: v1.1.0")

    updated = apply_zip_update_from_archive(update_zip, target)
    assert updated == 2
    assert (target / "src" / "hello.py").read_text(encoding="utf-8") == "VERSION = '1.1.0'"
    assert (target / "config" / "settings.example.yaml").read_text(encoding="utf-8") == "example: v1.1.0"
    # User's personal configs MUST remain untouched!
    assert "sk-keep-me" in (target / "config" / "settings.yaml").read_text(encoding="utf-8")
    assert "my_crew" in (target / "config" / "crew_profile.yaml").read_text(encoding="utf-8")


def test_v8_stage0_summary_never_opening_and_drop_pov_disconnects():
    import numpy as np
    from src.pipeline.stage0_segment import (
        _classify_au_screen,
        _filter_false_openings_near_summaries,
        _pair_matches_and_drop_disconnects,
    )

    # 1. Build a synthetic opening screen (pure black corners & far-left, colored banner + crewmates)
    h, w = 180, 320
    opening_img = np.zeros((h, w, 3), dtype=np.uint8)
    opening_img[25:55, 85:235] = (40, 60, 230)     # bright red/orange upper title banner
    opening_img[80:125, 110:210] = (220, 180, 30)  # colorful center crewmates
    kind_open, _ = _classify_au_screen(opening_img, luma_thresh=20.0)
    assert kind_open == "opening"

    # 2. Same banner/crewmates + far-left '游戏总结' roster text (even before bottom buttons fade in!)
    # MUST be classified as 'summary' and NEVER 'opening'!
    summary_no_btn = opening_img.copy()
    summary_no_btn[22:92, 20:65] = (230, 230, 230)  # far-left player roster list (x: 6%~20%, y: 12%~51%)
    kind_sum, _ = _classify_au_screen(summary_no_btn, luma_thresh=20.0)
    assert kind_sum == "summary"

    # 3. Post-summary transition flash (within 15s after summary end) must be filtered out
    clean_rev, clean_sum = _filter_false_openings_near_summaries(
        reveal_clusters=[(140.0, 142.0, 0.30), (622.0, 624.0, 0.20)],
        summary_clusters=[(600.0, 615.0)],
    )
    assert len(clean_rev) == 1 and clean_rev[0][0] == 140.0
    assert clean_sum[0][1] >= 624.0

    # 4. Drop POV-disconnected matches (no paired end summary) while keeping Role Draft -> Summary matches
    reveals = [
        (140.0, 142.0, 0.30),   # Match 1: complete (draft 100..135 -> summary 600..615)
        (735.0, 737.0, 0.28),   # Match 2: POV disconnected mid-game (NO summary!) -> MUST DROP
        (900.0, 902.0, 0.31),   # Match 3: complete (draft 860..895 -> summary 1500..1515)
        (1650.0, 1652.0, 0.27), # Match 4: POV disconnected on last match (NO summary!) -> MUST DROP
    ]
    summaries = [(600.0, 615.0), (1500.0, 1515.0)]
    draft_hits = (
        [float(t) for t in range(100, 136, 2)]
        + [float(t) for t in range(700, 731, 2)]
        + [float(t) for t in range(860, 896, 2)]
    )
    starts, end_hints, sum_thumbs, dropped = _pair_matches_and_drop_disconnects(
        reveal_clusters=reveals,
        summary_clusters=summaries,
        draft_hits=draft_hits,
        duration_sec=1800.0,
        min_match_sec=90.0,
    )
    assert dropped == 2
    assert len(starts) == 2
    # Match 1 snapped to Role Draft (~98.5s) and ends at summary (615s)
    assert 97.0 <= starts[0][0] <= 100.0
    assert end_hints[0] == 615.0 and sum_thumbs[0] == 600.0
    # Match 3 snapped to Role Draft (~858.5s) and ends at summary (1515s)
    assert 857.0 <= starts[1][0] <= 860.0
    assert end_hints[1] == 1515.0 and sum_thumbs[1] == 1500.0
