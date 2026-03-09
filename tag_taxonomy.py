"""
O*NET Taxonomy Tagger
======================
Maps benchmark task results to O*NET work domains and skills.

Uses a built-in simplified mapping (no external files needed) based on
the CMU/Stanford paper's taxonomy structure. For full taxonomy detail,
download the JSONs from:
  https://github.com/zorazrw/ai4work-resources/blob/main/real_work/taxonomy/

Usage:
    python tag_taxonomy.py results.json              # Tag a results file
    python tag_taxonomy.py results.json --output tagged_results.json
"""

import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict

# ──────────────────────────────────────────────────────────────
# SIMPLIFIED O*NET DOMAIN TAXONOMY (23 Job Families)
# Source: O*NET / BLS Standard Occupational Classification
# ──────────────────────────────────────────────────────────────
DOMAIN_TAXONOMY = {
    "management": {
        "label": "Management",
        "employment": 11_000_000,
        "median_salary": 120_935,
        "keywords": [
            "manager", "management", "executive", "director", "supervisor",
            "leadership", "strategic planning", "organizational",
            "project management", "team lead", "operations manager",
            "prioritize", "delegate", "resource allocation",
        ],
    },
    "business_finance": {
        "label": "Business & Financial Operations",
        "employment": 9_800_000,
        "median_salary": 83_360,
        "keywords": [
            "financial", "accounting", "budget", "audit", "invoice",
            "expense", "revenue", "profit", "tax", "bookkeeping",
            "compliance", "analyst", "investment", "banking", "insurance",
            "accounts payable", "accounts receivable", "payroll",
        ],
    },
    "computer_math": {
        "label": "Computer & Mathematical",
        "employment": 5_200_000,
        "median_salary": 108_524,
        "keywords": [
            "software", "programming", "code", "developer", "algorithm",
            "database", "api", "debug", "python", "javascript", "sql",
            "machine learning", "data science", "cybersecurity",
            "IT", "system admin", "devops", "cloud", "deployment",
        ],
    },
    "architecture_engineering": {
        "label": "Architecture & Engineering",
        "employment": 2_600_000,
        "median_salary": 97_911,
        "keywords": [
            "engineer", "engineering", "blueprint", "CAD", "design spec",
            "structural", "mechanical", "electrical", "civil",
            "manufacturing", "quality control", "testing procedure",
            "safety standard", "industrial", "prototype",
        ],
    },
    "life_social_science": {
        "label": "Life, Physical & Social Science",
        "employment": 1_400_000,
        "median_salary": 82_311,
        "keywords": [
            "research", "experiment", "hypothesis", "laboratory",
            "scientific", "biology", "chemistry", "physics",
            "environmental", "data analysis", "statistical",
            "peer review", "methodology", "clinical trial",
        ],
    },
    "legal": {
        "label": "Legal",
        "employment": 1_300_000,
        "median_salary": 116_645,
        "keywords": [
            "legal", "lawyer", "attorney", "court", "litigation",
            "contract", "compliance", "regulation", "statute",
            "intellectual property", "patent", "trademark",
            "legal brief", "deposition", "paralegal",
        ],
    },
    "education": {
        "label": "Educational Instruction & Library",
        "employment": 7_300_000,
        "median_salary": 62_751,
        "keywords": [
            "teaching", "curriculum", "student", "classroom",
            "education", "training program", "workshop",
            "lesson plan", "academic", "tutoring", "instruction",
        ],
    },
    "arts_media": {
        "label": "Arts, Design, Entertainment, Sports & Media",
        "employment": 2_100_000,
        "median_salary": 62_656,
        "keywords": [
            "creative writing", "content", "blog", "article",
            "journalism", "editor", "film", "video production",
            "graphic design", "animation", "photography",
            "social media", "marketing copy", "advertising",
            "producer", "director", "script", "storyboard",
        ],
    },
    "healthcare": {
        "label": "Healthcare Practitioners & Technical",
        "employment": 9_200_000,
        "median_salary": 90_473,
        "keywords": [
            "patient", "medical", "clinical", "diagnosis",
            "treatment", "nurse", "physician", "pharmacy",
            "healthcare", "care plan", "symptom", "prescription",
            "hospital", "therapeutic", "vital signs",
        ],
    },
    "office_admin": {
        "label": "Office & Administrative Support",
        "employment": 18_200_000,
        "median_salary": 47_742,
        "keywords": [
            "administrative", "office", "clerical", "data entry",
            "filing", "scheduling", "calendar", "appointment",
            "correspondence", "receptionist", "secretary",
            "meeting notes", "action items", "email draft",
            "travel arrangement", "expense report", "memo",
        ],
    },
    "sales": {
        "label": "Sales & Related",
        "employment": 16_500_000,
        "median_salary": 43_809,
        "keywords": [
            "sales", "customer", "client", "prospect",
            "pitch", "proposal", "negotiation", "closing",
            "CRM", "lead generation", "cold email", "follow-up",
            "product description", "pricing", "quota",
            "customer service", "complaint", "refund",
        ],
    },
    "food_service": {
        "label": "Food Preparation & Serving",
        "employment": 13_600_000,
        "median_salary": 34_086,
        "keywords": [
            "food", "restaurant", "menu", "recipe", "catering",
            "food safety", "kitchen", "serving",
        ],
    },
    "production": {
        "label": "Production",
        "employment": 7_000_000,
        "median_salary": 48_796,
        "keywords": [
            "assembly", "manufacturing line", "production schedule",
            "quality assurance", "inventory", "supply chain",
            "warehouse", "shipping", "logistics",
        ],
    },
    "transportation": {
        "label": "Transportation & Material Moving",
        "employment": 13_000_000,
        "median_salary": 45_473,
        "keywords": [
            "logistics", "shipping", "freight", "delivery",
            "routing", "fleet", "dispatch", "warehouse",
        ],
    },
    "construction": {
        "label": "Construction & Extraction",
        "employment": 6_300_000,
        "median_salary": 58_664,
        "keywords": [
            "construction", "building", "site", "contractor",
            "permit", "inspection", "zoning",
        ],
    },
    "personal_care": {
        "label": "Personal Care & Service",
        "employment": 3_100_000,
        "median_salary": 36_354,
        "keywords": [
            "personal care", "grooming", "fitness", "wellness",
            "childcare", "eldercare",
        ],
    },
    "protective_service": {
        "label": "Protective Service",
        "employment": 3_700_000,
        "median_salary": 56_882,
        "keywords": [
            "security", "police", "fire", "emergency",
            "surveillance", "investigation", "detective",
        ],
    },
    "community_social": {
        "label": "Community & Social Service",
        "employment": 2_100_000,
        "median_salary": 57_625,
        "keywords": [
            "social work", "counseling", "community outreach",
            "nonprofit", "advocacy", "case management",
        ],
    },
}

# ──────────────────────────────────────────────────────────────
# SIMPLIFIED O*NET SKILL TAXONOMY (4 categories → 9 mid → 41 fine)
# Simplified to the 9 mid-level for practical tagging
# ──────────────────────────────────────────────────────────────
SKILL_TAXONOMY = {
    "looking_receiving_info": {
        "label": "Looking For & Receiving Information",
        "parent": "Information Input",
        "keywords": [
            "search", "find", "look up", "research", "gather",
            "retrieve", "browse", "locate information",
            "read", "review document", "inspect",
        ],
    },
    "identifying_evaluating_info": {
        "label": "Identifying & Evaluating Information",
        "parent": "Information Input",
        "keywords": [
            "evaluate", "assess", "judge", "determine",
            "classify", "categorize", "identify", "verify",
            "validate", "check", "audit", "compare",
        ],
    },
    "coordinating_managing": {
        "label": "Coordinating, Developing, Managing & Advising",
        "parent": "Interacting with Others",
        "keywords": [
            "manage", "coordinate", "supervise", "delegate",
            "mentor", "advise", "coach", "lead", "guide",
            "develop team", "train", "teach", "onboard",
        ],
    },
    "communicating_interacting": {
        "label": "Communicating & Interacting",
        "parent": "Interacting with Others",
        "keywords": [
            "email", "communicate", "present", "discuss",
            "negotiate", "persuade", "explain", "correspond",
            "customer service", "respond to", "reply",
            "draft message", "write letter", "memo",
            "meeting", "conference", "collaborate",
        ],
    },
    "administering": {
        "label": "Administering",
        "parent": "Interacting with Others",
        "keywords": [
            "organize", "file", "schedule", "arrange",
            "coordinate logistics", "book", "reserve",
            "maintain records", "process paperwork",
            "track", "monitor progress", "follow up",
        ],
    },
    "info_data_processing": {
        "label": "Information & Data Processing",
        "parent": "Mental Processes",
        "keywords": [
            "analyze data", "process", "calculate", "compute",
            "summarize", "synthesize", "compile", "aggregate",
            "extract", "transform", "parse", "tabulate",
            "statistics", "spreadsheet", "database query",
        ],
    },
    "reasoning_decision": {
        "label": "Reasoning & Decision Making",
        "parent": "Mental Processes",
        "keywords": [
            "decide", "reason", "logic", "problem-solving",
            "strategy", "plan", "prioritize", "weigh options",
            "critical thinking", "diagnose", "troubleshoot",
            "recommend", "pros and cons", "trade-off",
        ],
    },
    "physical_manual": {
        "label": "Performing Physical & Manual Activities",
        "parent": "Work Output",
        "keywords": [
            "physical", "manual", "lift", "carry", "assemble",
            "operate equipment", "drive", "construct",
        ],
    },
    "complex_technical": {
        "label": "Performing Complex & Technical Activities",
        "parent": "Work Output",
        "keywords": [
            "code", "program", "develop software", "implement",
            "configure", "deploy", "architect", "design system",
            "build", "create", "produce", "generate",
            "write report", "draft document", "compose",
            "format", "edit", "proofread", "compile report",
        ],
    },
}


# ──────────────────────────────────────────────────────────────
# TAGGER
# ──────────────────────────────────────────────────────────────
class TaxonomyTagger:
    """Tags benchmark tasks with O*NET domain and skill categories."""
    
    def __init__(self):
        self.domain_tax = DOMAIN_TAXONOMY
        self.skill_tax = SKILL_TAXONOMY
    
    def tag_task(self, prompt: str, task_name: str = "", category: str = "") -> dict:
        """
        Tag a single task with domain and skill categories.
        Returns dict with primary domain, primary skill, and all matches.
        """
        text = f"{prompt} {task_name} {category}".lower()
        
        # Score each domain
        domain_scores = {}
        for domain_id, domain in self.domain_tax.items():
            score = sum(1 for kw in domain["keywords"] if kw in text)
            if score > 0:
                domain_scores[domain_id] = score
        
        # Score each skill
        skill_scores = {}
        for skill_id, skill in self.skill_tax.items():
            score = sum(1 for kw in skill["keywords"] if kw in text)
            if score > 0:
                skill_scores[skill_id] = score
        
        # Primary = highest scoring
        primary_domain = max(domain_scores, key=domain_scores.get) if domain_scores else "office_admin"
        primary_skill = max(skill_scores, key=skill_scores.get) if skill_scores else "complex_technical"
        
        return {
            "primary_domain": primary_domain,
            "primary_domain_label": self.domain_tax[primary_domain]["label"],
            "primary_skill": primary_skill,
            "primary_skill_label": self.skill_tax[primary_skill]["label"],
            "primary_skill_parent": self.skill_tax[primary_skill]["parent"],
            "all_domains": {
                d: {"label": self.domain_tax[d]["label"], "score": s}
                for d, s in sorted(domain_scores.items(), key=lambda x: -x[1])
            },
            "all_skills": {
                s: {"label": self.skill_tax[s]["label"], "score": sc}
                for s, sc in sorted(skill_scores.items(), key=lambda x: -x[1])
            },
        }
    
    def tag_results_file(self, results_path: str) -> dict:
        """
        Tag all results in a benchmark results JSON file.
        Works with both run_benchmarks.py and run_gdpval.py output formats.
        """
        with open(results_path) as f:
            data = json.load(f)
        
        results = data.get("results", [])
        tagged_results = []
        
        for r in results:
            # Handle both formats
            prompt = r.get("prompt", r.get("prompt_preview", ""))
            name = r.get("name", r.get("task_id", ""))
            category = r.get("category", r.get("sector", ""))
            
            tags = self.tag_task(prompt, name, category)
            r["taxonomy"] = tags
            tagged_results.append(r)
        
        data["results"] = tagged_results
        data["taxonomy_version"] = "onet-simplified-v1"
        return data
    
    def compute_domain_scores(self, tagged_results: list, score_key: str = None) -> dict:
        """
        Compute completion/quality percentage by domain.
        
        score_key: field name for quality score. If None, uses a binary
                   "did the model produce a non-empty response" metric.
        """
        domain_stats = defaultdict(lambda: {"total": 0, "passed": 0, "scores": []})
        
        for r in tagged_results:
            domain = r["taxonomy"]["primary_domain"]
            domain_stats[domain]["total"] += 1
            
            if score_key and score_key in r:
                score = r[score_key]
                domain_stats[domain]["scores"].append(score)
                if score > 0:
                    domain_stats[domain]["passed"] += 1
            else:
                # Binary: did it produce a non-empty response?
                response = r.get("response", "")
                has_output = len(response.strip()) > 50
                if has_output:
                    domain_stats[domain]["passed"] += 1
                    domain_stats[domain]["scores"].append(1.0)
                else:
                    domain_stats[domain]["scores"].append(0.0)
        
        result = {}
        for domain_id, stats in domain_stats.items():
            label = self.domain_tax[domain_id]["label"]
            pct = (stats["passed"] / stats["total"] * 100) if stats["total"] > 0 else 0
            avg_score = sum(stats["scores"]) / len(stats["scores"]) if stats["scores"] else 0
            result[domain_id] = {
                "label": label,
                "total_tasks": stats["total"],
                "passed": stats["passed"],
                "percentage": round(pct, 1),
                "avg_score": round(avg_score, 3),
            }
        
        return result
    
    def compute_skill_scores(self, tagged_results: list) -> dict:
        """Same as domain but for skills."""
        skill_stats = defaultdict(lambda: {"total": 0, "passed": 0})
        
        for r in tagged_results:
            skill = r["taxonomy"]["primary_skill"]
            skill_stats[skill]["total"] += 1
            response = r.get("response", "")
            if len(response.strip()) > 50:
                skill_stats[skill]["passed"] += 1
        
        result = {}
        for skill_id, stats in skill_stats.items():
            label = self.skill_tax[skill_id]["label"]
            parent = self.skill_tax[skill_id]["parent"]
            pct = (stats["passed"] / stats["total"] * 100) if stats["total"] > 0 else 0
            result[skill_id] = {
                "label": label,
                "parent": parent,
                "total_tasks": stats["total"],
                "passed": stats["passed"],
                "percentage": round(pct, 1),
            }
        
        return result
    
    def generate_star_map_data(self, tagged_results: list) -> dict:
        """
        Generate the data needed for the radar/star chart.
        Returns domain percentages and skill percentages.
        """
        domain_scores = self.compute_domain_scores(tagged_results)
        skill_scores = self.compute_skill_scores(tagged_results)
        
        return {
            "domains": domain_scores,
            "skills": skill_scores,
        }


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print("Usage: python tag_taxonomy.py <results_file.json> [--output tagged.json]")
        sys.exit(1)
    
    results_path = sys.argv[1]
    output_path = None
    
    for i, arg in enumerate(sys.argv):
        if arg == "--output" and i + 1 < len(sys.argv):
            output_path = sys.argv[i + 1]
    
    tagger = TaxonomyTagger()
    tagged_data = tagger.tag_results_file(results_path)
    
    results = tagged_data["results"]
    star_data = tagger.generate_star_map_data(results)
    tagged_data["star_map"] = star_data
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"  TAXONOMY TAGGING RESULTS")
    print(f"  Model: {tagged_data.get('model', 'Unknown')}")
    print(f"  Tasks tagged: {len(results)}")
    print(f"{'='*70}")
    
    print(f"\n  BY DOMAIN (O*NET Job Family):")
    print(f"  {'Domain':<45} {'Tasks':>5} {'Pass%':>7}")
    print(f"  {'─'*43}  {'─'*5} {'─'*7}")
    for domain_id, data in sorted(star_data["domains"].items(), key=lambda x: -x[1]["percentage"]):
        print(f"  {data['label']:<45} {data['total_tasks']:>5} {data['percentage']:>6.1f}%")
    
    print(f"\n  BY SKILL (O*NET Work Activity):")
    print(f"  {'Skill':<45} {'Tasks':>5} {'Pass%':>7}")
    print(f"  {'─'*43}  {'─'*5} {'─'*7}")
    for skill_id, data in sorted(star_data["skills"].items(), key=lambda x: -x[1]["percentage"]):
        parent = f" [{data['parent']}]"
        print(f"  {data['label']:<45} {data['total_tasks']:>5} {data['percentage']:>6.1f}%")
    
    # Save
    if output_path:
        save_path = Path(output_path)
    else:
        save_path = Path(results_path).with_suffix('.tagged.json')
    
    with open(save_path, "w") as f:
        json.dump(tagged_data, f, indent=2)
    
    print(f"\n  ✓ Tagged results saved to: {save_path}")
    print(f"  ✓ Star map data included in output")
    print(f"\n  Next: python generate_star_map.py {save_path}")


if __name__ == "__main__":
    main()
