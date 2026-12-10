from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set

import yaml

from src.core.config import AppSettings, CrewProfile, RoleCard


class SkillLoader:
    """Dynamically loads modular AU Skills and injects only active roles for the current match."""

    def __init__(self, settings: AppSettings, crew: CrewProfile):
        self.settings = settings
        self.crew = crew
        self.skills_dir = settings.paths.resolve(settings.paths.skills_dir)

    def read_skill_md(self, skill_name: str) -> str:
        path = self.skills_dir / skill_name / "SKILL.md"
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    def list_skills(self) -> List[Dict[str, str]]:
        if not self.skills_dir.exists():
            return []
        result = []
        for sub in sorted(self.skills_dir.iterdir()):
            md = sub / "SKILL.md"
            if sub.is_dir() and md.exists():
                result.append({
                    "name": sub.name,
                    "path": str(md),
                    "content": md.read_text(encoding="utf-8"),
                })
        return result

    def save_skill_md(self, skill_name: str, content: str) -> Path:
        path = self.skills_dir / skill_name / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def load_all_roles(self) -> List[RoleCard]:
        roles_by_name: Dict[str, RoleCard] = {}
        base_yaml = self.skills_dir / "au-mod-knowledge" / "roles_tou_edited.yaml"
        if base_yaml.exists():
            raw = yaml.safe_load(base_yaml.read_text(encoding="utf-8")) or {}
            for item in raw.get("roles", []):
                card = RoleCard.model_validate(item)
                roles_by_name[card.name] = card
        # Crew custom_roles override or extend base roles
        for card in self.crew.custom_roles:
            if card.name and not card.name.startswith("示例"):
                roles_by_name[card.name] = card
        return list(roles_by_name.values())

    def match_relevant_roles(self, pov_role: str, transcript_text: str) -> List[RoleCard]:
        """Select only roles relevant to this match (POV role + roles mentioned in speech)."""
        all_roles = self.load_all_roles()
        matched: List[RoleCard] = []
        seen: Set[str] = set()
        haystack = f"{pov_role}\n{transcript_text}".lower()

        for card in all_roles:
            names = [card.name] + list(card.aliases)
            if any(n.lower() in haystack for n in names if n):
                if card.name not in seen:
                    seen.add(card.name)
                    matched.append(card)

        # Always include core high-impact Mod roles if very few matched
        if len(matched) < 4:
            for core_name in ("警长", "正义赌怪", "邪恶赌怪", "小丑", "恋人"):
                for card in all_roles:
                    if card.name == core_name and card.name not in seen:
                        seen.add(card.name)
                        matched.append(card)
        return matched

    def build_crew_context_md(self, relevant_roles: Optional[List[RoleCard]] = None) -> str:
        lines = [
            f"## 车队与 Mod 运行环境",
            f"- Mod 基础：{self.crew.mod_base}",
            f"- 会议发言规则：{'顺序麦（从报告人起，存活玩家网格从左到右、从上往下依次发言）' if self.crew.speaking_mode == 'sequential_mic' else self.crew.speaking_mode}",
            "",
            "### 队友花名册",
        ]
        for p in self.crew.players:
            alias_str = " / ".join(p.aliases) if p.aliases else "无"
            lines.append(f"- **{p.game_id}**（颜色：{p.color or '未知'}，外号：{alias_str}）— {p.notes}")

        if self.crew.house_rules:
            lines.append("\n### 车队村规（踩线违宪高光）")
            for r in self.crew.house_rules:
                lines.append(f"- **{r.name}** [权重:{r.highlight_boost}]：{r.description}")

        if self.crew.slang_glossary:
            lines.append("\n### 车队黑话词典")
            for k, v in self.crew.slang_glossary.items():
                lines.append(f"- `{k}`：{v}")

        if relevant_roles:
            lines.append("\n### 本局激活/提及的 Mod 职业卡片")
            for rc in relevant_roles:
                triggers = "；".join(rc.highlight_triggers)
                lines.append(
                    f"- **{rc.name}**（{rc.faction} | {rc.archetype}）：{rc.mechanics} | 高光点：{triggers}"
                )
        return "\n".join(lines)

    def build_map_topology_md(self, map_name: str, transcript_text: str = "") -> str:
        """Load matching map topology (floors, elevators, vents, devices) for accurate pathing/alibi deduction."""
        topo_path = self.skills_dir / "au-mod-knowledge" / "maps_topology.yaml"
        if not topo_path.exists():
            return ""
        raw = yaml.safe_load(topo_path.read_text(encoding="utf-8")) or {}
        maps_list = raw.get("maps") or []
        haystack = f"{map_name}\n{transcript_text[:2000]}".lower()

        matched = None
        for mp in maps_list:
            names = [str(mp.get("name") or "")] + [str(a) for a in (mp.get("aliases") or [])]
            if any(n and n.lower() in (map_name or "").lower() for n in names):
                matched = mp
                break
        if matched is None:
            # Fallback: infer from transcript room keywords (e.g., 镇流器房/中庭/面罩 -> Submerged, 间歇室/档案室/军械库 -> Airship)
            if any(k in haystack for k in ("镇流器房", "下层中庭", "上层中庭", "氧气面罩", "防毒面罩", "潜水艇", "submerged")):
                matched = next((m for m in maps_list if "submerged" in str(m.get("name", "")).lower()), None)
            elif any(k in haystack for k in ("间歇室", "军械库", "档案室", "观景台", "飞艇", "airship")):
                matched = next((m for m in maps_list if "airship" in str(m.get("name", "")).lower()), None)
        if not matched:
            return ""

        lines = [f"## 当前地图空间拓扑与脚程常识：{matched.get('name')}"]
        if matched.get("summary"):
            lines.append(f"- 地形特点：{matched['summary']}")
        if isinstance(matched.get("floors"), dict):
            for fl, rms in matched["floors"].items():
                if isinstance(rms, list):
                    lines.append(f"- **{fl}**：{'、'.join(str(x) for x in rms)}")
        for key, label in (
            ("elevators", "电梯连通"),
            ("vents", "管道连通"),
            ("devices_and_sabotages", "信息设备与破坏点"),
            ("deduction_tips", "盘脚程铁律"),
        ):
            items = matched.get(key) or []
            if items:
                lines.append(f"### {label}")
                for it in items:
                    lines.append(f"- {it}")
        return "\n".join(lines)

    def assemble_analyst_system_prompt(
        self,
        pov_role: str,
        transcript_text: str,
        map_name: str = "",
    ) -> str:
        relevant_roles = self.match_relevant_roles(pov_role, transcript_text)
        parts = [
            self.read_skill_md("au-core-mechanics"),
            self.read_skill_md("au-mod-knowledge"),
            self.read_skill_md("au-deduction-logic"),
            self.build_map_topology_md(map_name, transcript_text),
            self.build_crew_context_md(relevant_roles),
        ]
        return "\n\n---\n\n".join(p for p in parts if p)

    def assemble_director_system_prompt(self, style_prompt_block: str = "") -> str:
        parts = [
            self.read_skill_md("au-clip-director"),
            style_prompt_block.strip(),
            self.build_crew_context_md(relevant_roles=None),
        ]
        return "\n\n---\n\n".join(p for p in parts if p)
