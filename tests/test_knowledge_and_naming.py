from __future__ import annotations

from src.core.config import load_crew_profile, load_settings
from src.core.models import ClipPlan
from src.llm.skill_loader import SkillLoader
from src.pipeline.stage4_render import _build_safe_bilibili_filename


def test_skill_loader_six_maps_and_conditional_toue_refs():
    settings = load_settings()
    crew = load_crew_profile(settings)
    loader = SkillLoader(settings, crew)

    # 1. Verify all 6 maps match by name or transcript keyword fallback
    for map_name, expected in (
        ("Submerged", "Submerged"),
        ("Airship", "Airship"),
        ("Polus", "Polus"),
        ("The Skeld", "Skeld"),
        ("The Fungle", "Fungle"),
        ("MIRA HQ", "MIRA"),
    ):
        md = loader.build_map_topology_md(map_name)
        assert expected in md, f"Expected {expected} in map topology for {map_name}"

    assert "Fungle" in loader.build_map_topology_md("", "我刚坐滑索去瞭望台看望远镜")
    assert "MIRA" in loader.build_map_topology_md("", "我刚在通讯室看了通行日志")

    # 2. Verify roles_tou_edited.yaml loaded cleanly with populated highlight_triggers
    roles = loader.load_all_roles()
    assert len(roles) >= 110
    roles_by_name = {r.name: r for r in roles}
    for key_role in ("警长", "小丑", "迷乱旋涡", "吸血鬼", "狱卒", "污点证人", "纵火狂", "摄梦人"):
        assert key_role in roles_by_name
        assert len(roles_by_name[key_role].highlight_triggers) >= 1

    # 3. Conditional injection: baseline without Medic/Vortox should NOT inject 56-color table or Vortox rules
    base_roles = loader.match_relevant_roles("伪装者", "我在食堂做任务，没看到人")
    base_ref = loader.build_conditional_tou_reference_md(base_roles, "我在食堂做任务")
    assert "TOUE 56色深浅色源码对照表" not in base_ref
    assert "迷乱旋涡（Vortox）信息干扰核验" not in base_ref

    # 4. Conditional injection: mentioning 法医 + 迷乱旋涡 + 清理者 triggers all 3 relevant blocks
    rich_transcript = "我是法医，尸检说浅色凶手，但时间不对疑似迷乱旋涡，而且场上清理者清尸了"
    rich_roles = loader.match_relevant_roles("法医", rich_transcript)
    rich_ref = loader.build_conditional_tou_reference_md(rich_roles, rich_transcript)
    assert "TOUE 56色深浅色源码对照表" in rich_ref
    assert "罗望子(Tamarind" in rich_ref
    assert "迷乱旋涡（Vortox）信息干扰核验" in rich_ref
    assert "秃鹫 / 清理者 / 鹈鹕" in rich_ref

    # 5. Analyst system prompt respects blockGameEnd=OFF and '养猪' slang
    analyst_prompt = loader.assemble_analyst_system_prompt("警长", "这把红狼在养猪", map_name="Airship")
    assert "blockGameEnd = OFF" in analyst_prompt
    assert "养猪" in analyst_prompt
    assert "养保镖" not in analyst_prompt
    assert "原版 v17–v19 新职业" in analyst_prompt


def test_bilibili_safe_filename_generation():
    used: set = set()

    full_plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="【AU整活】红狼顶级养猪局? 警长:一枪走火/全员笑瘫!",
    )
    fn_full = _build_safe_bilibili_filename(full_plan, short_index=0, used_names=used)
    assert fn_full.startswith("整局_【AU整活】红狼顶级养猪局？")
    assert fn_full.endswith(".mp4")
    for bad in ('\\', '/', ':', '*', '?', '"', '<', '>'):
        assert bad not in fn_full

    short1 = ClipPlan(
        clip_id="short_01",
        clip_type="short_clip",
        title="上一秒铁口直断保真凶，下一秒结算页直接当场社死！",
    )
    fn_s1 = _build_safe_bilibili_filename(short1, short_index=1, used_names=used)
    assert fn_s1 == "切片01_上一秒铁口直断保真凶，下一秒结算页直接当场社死！.mp4"

    # Duplicate title should deduplicate cleanly
    short2 = ClipPlan(
        clip_id="short_02",
        clip_type="short_clip",
        title="上一秒铁口直断保真凶，下一秒结算页直接当场社死！",
    )
    fn_s2 = _build_safe_bilibili_filename(short2, short_index=1, used_names=used)
    assert fn_s2 == "切片01_上一秒铁口直断保真凶，下一秒结算页直接当场社死！_2.mp4"

    # Empty / illegal-only title falls back to clip_id
    empty_plan = ClipPlan(clip_id="short_03", clip_type="short_clip", title="   ///***   ")
    fn_empty = _build_safe_bilibili_filename(empty_plan, short_index=3, used_names=used)
    assert fn_empty == "short_03.mp4"

    # Very long title is truncated cleanly
    long_plan = ClipPlan(
        clip_id="full_recap",
        clip_type="full_recap",
        title="【AU超级无敌宇宙第一爆笑名场面】" + "反转" * 40,
    )
    fn_long = _build_safe_bilibili_filename(long_plan, short_index=0, used_names=used)
    assert len(fn_long) <= 60
    assert fn_long.endswith(".mp4")
