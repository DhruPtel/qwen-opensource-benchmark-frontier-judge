import { useState, useMemo } from "react";
import { Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer, Tooltip, Legend } from "recharts";

// Demo data — replace with your actual tagged results
const DEMO_DOMAIN_DATA = {
  "Management": { tasks: 8, passed: 3, pct: 37.5 },
  "Business & Finance": { tasks: 12, passed: 7, pct: 58.3 },
  "Computer & Math": { tasks: 15, passed: 11, pct: 73.3 },
  "Architecture & Eng": { tasks: 5, passed: 2, pct: 40.0 },
  "Science": { tasks: 6, passed: 3, pct: 50.0 },
  "Legal": { tasks: 4, passed: 1, pct: 25.0 },
  "Education": { tasks: 3, passed: 2, pct: 66.7 },
  "Arts & Media": { tasks: 10, passed: 7, pct: 70.0 },
  "Healthcare": { tasks: 8, passed: 3, pct: 37.5 },
  "Office & Admin": { tasks: 18, passed: 13, pct: 72.2 },
  "Sales": { tasks: 10, passed: 6, pct: 60.0 },
  "Production": { tasks: 4, passed: 1, pct: 25.0 },
};

const DEMO_SKILL_DATA = {
  "Receiving Info": { tasks: 14, passed: 9, pct: 64.3, parent: "Information Input" },
  "Evaluating Info": { tasks: 12, passed: 6, pct: 50.0, parent: "Information Input" },
  "Coordinating": { tasks: 8, passed: 3, pct: 37.5, parent: "Interacting" },
  "Communicating": { tasks: 16, passed: 11, pct: 68.8, parent: "Interacting" },
  "Administering": { tasks: 10, passed: 7, pct: 70.0, parent: "Interacting" },
  "Data Processing": { tasks: 14, passed: 9, pct: 64.3, parent: "Mental Processes" },
  "Reasoning": { tasks: 12, passed: 5, pct: 41.7, parent: "Mental Processes" },
  "Physical": { tasks: 2, passed: 0, pct: 0.0, parent: "Work Output" },
  "Technical Output": { tasks: 18, passed: 13, pct: 72.2, parent: "Work Output" },
};

const PARENT_COLORS = {
  "Information Input": "#f59e0b",
  "Interacting": "#8b5cf6",
  "Mental Processes": "#3b82f6",
  "Work Output": "#10b981",
};

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const d = payload[0]?.payload;
  if (!d) return null;
  return (
    <div style={{
      background: "#1a1a2e",
      border: "1px solid rgba(255,255,255,0.15)",
      borderRadius: 8,
      padding: "10px 14px",
      fontFamily: "'JetBrains Mono', monospace",
      fontSize: 12,
      color: "#e0e0e0",
      boxShadow: "0 4px 20px rgba(0,0,0,0.5)",
    }}>
      <div style={{ fontWeight: 700, color: "#fff", marginBottom: 4 }}>{d.name}</div>
      <div>Score: <span style={{ color: "#7dd3fc", fontWeight: 600 }}>{d.value}%</span></div>
      <div>Tasks: {d.passed}/{d.tasks}</div>
      {d.parent && <div style={{ color: "#a0a0a0", marginTop: 2 }}>{d.parent}</div>}
    </div>
  );
};

const StatCard = ({ label, value, sub, color }) => (
  <div style={{
    background: "rgba(255,255,255,0.04)",
    border: "1px solid rgba(255,255,255,0.08)",
    borderRadius: 10,
    padding: "14px 18px",
    flex: 1,
    minWidth: 140,
  }}>
    <div style={{ fontSize: 11, color: "#8a8a9a", textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 4 }}>{label}</div>
    <div style={{ fontSize: 26, fontWeight: 700, color: color || "#7dd3fc", fontFamily: "'JetBrains Mono', monospace" }}>{value}</div>
    {sub && <div style={{ fontSize: 11, color: "#6a6a7a", marginTop: 2 }}>{sub}</div>}
  </div>
);

export default function StarMap() {
  const [view, setView] = useState("domain");
  const [inputData, setInputData] = useState(null);
  const [modelName, setModelName] = useState("Qwen2.5-3B-Instruct");

  const domainData = useMemo(() => {
    const src = inputData?.domains || DEMO_DOMAIN_DATA;
    return Object.entries(src).map(([name, d]) => ({
      name: name.length > 18 ? name.slice(0, 16) + "…" : name,
      fullName: name,
      value: d.pct ?? d.percentage ?? 0,
      tasks: d.tasks ?? d.total_tasks ?? 0,
      passed: d.passed ?? 0,
    }));
  }, [inputData]);

  const skillData = useMemo(() => {
    const src = inputData?.skills || DEMO_SKILL_DATA;
    return Object.entries(src).map(([name, d]) => ({
      name: name.length > 18 ? name.slice(0, 16) + "…" : name,
      fullName: name,
      value: d.pct ?? d.percentage ?? 0,
      tasks: d.tasks ?? d.total_tasks ?? 0,
      passed: d.passed ?? 0,
      parent: d.parent || "",
    }));
  }, [inputData]);

  const activeData = view === "domain" ? domainData : skillData;

  const stats = useMemo(() => {
    const vals = activeData.map(d => d.value);
    const totalTasks = activeData.reduce((s, d) => s + d.tasks, 0);
    const totalPassed = activeData.reduce((s, d) => s + d.passed, 0);
    const avg = vals.length ? (vals.reduce((a, b) => a + b, 0) / vals.length) : 0;
    const best = activeData.reduce((a, b) => a.value > b.value ? a : b, activeData[0]);
    const worst = activeData.reduce((a, b) => a.value < b.value ? a : b, activeData[0]);
    return { avg, best, worst, totalTasks, totalPassed };
  }, [activeData]);

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        const json = JSON.parse(ev.target.result);
        if (json.star_map) {
          setInputData({
            domains: json.star_map.domains,
            skills: json.star_map.skills,
          });
          if (json.model) setModelName(json.model);
        } else {
          alert("JSON must contain a 'star_map' field. Run tag_taxonomy.py first.");
        }
      } catch {
        alert("Invalid JSON file");
      }
    };
    reader.readAsText(file);
  };

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0d0d1a",
      color: "#e0e0e0",
      fontFamily: "'Inter', -apple-system, sans-serif",
      padding: "32px 24px",
    }}>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />

      {/* Header */}
      <div style={{ maxWidth: 900, margin: "0 auto" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 4 }}>
          <div style={{
            width: 10, height: 10, borderRadius: "50%",
            background: "#7dd3fc", boxShadow: "0 0 12px #7dd3fc",
          }} />
          <h1 style={{
            fontSize: 13, fontWeight: 600, letterSpacing: 3,
            textTransform: "uppercase", color: "#7dd3fc", margin: 0,
            fontFamily: "'JetBrains Mono', monospace",
          }}>
            Model Capability Star Map
          </h1>
        </div>
        <h2 style={{
          fontSize: 28, fontWeight: 700, margin: "8px 0 4px",
          background: "linear-gradient(135deg, #e0e0e0, #7dd3fc)",
          WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
        }}>
          {modelName}
        </h2>
        <p style={{ fontSize: 13, color: "#6a6a7a", margin: "0 0 24px" }}>
          Performance across O*NET work domains and skills • {inputData ? "Live data" : "Demo data — upload tagged results"}
        </p>

        {/* Controls */}
        <div style={{ display: "flex", gap: 10, marginBottom: 24, flexWrap: "wrap", alignItems: "center" }}>
          <button
            onClick={() => setView("domain")}
            style={{
              padding: "8px 20px", borderRadius: 6, border: "1px solid",
              borderColor: view === "domain" ? "#7dd3fc" : "rgba(255,255,255,0.1)",
              background: view === "domain" ? "rgba(125,211,252,0.12)" : "transparent",
              color: view === "domain" ? "#7dd3fc" : "#8a8a9a",
              cursor: "pointer", fontSize: 13, fontWeight: 600,
              fontFamily: "'JetBrains Mono', monospace",
              transition: "all 0.2s",
            }}
          >
            Domains
          </button>
          <button
            onClick={() => setView("skill")}
            style={{
              padding: "8px 20px", borderRadius: 6, border: "1px solid",
              borderColor: view === "skill" ? "#a78bfa" : "rgba(255,255,255,0.1)",
              background: view === "skill" ? "rgba(167,139,250,0.12)" : "transparent",
              color: view === "skill" ? "#a78bfa" : "#8a8a9a",
              cursor: "pointer", fontSize: 13, fontWeight: 600,
              fontFamily: "'JetBrains Mono', monospace",
              transition: "all 0.2s",
            }}
          >
            Skills
          </button>
          <div style={{ flex: 1 }} />
          <label style={{
            padding: "8px 16px", borderRadius: 6,
            border: "1px solid rgba(255,255,255,0.1)",
            background: "rgba(255,255,255,0.04)",
            color: "#8a8a9a", cursor: "pointer", fontSize: 12,
            fontFamily: "'JetBrains Mono', monospace",
          }}>
            Upload tagged JSON
            <input type="file" accept=".json" onChange={handleFileUpload} style={{ display: "none" }} />
          </label>
        </div>

        {/* Stats */}
        <div style={{ display: "flex", gap: 12, marginBottom: 28, flexWrap: "wrap" }}>
          <StatCard label="Avg Score" value={`${stats.avg.toFixed(1)}%`} sub={`across ${activeData.length} categories`} />
          <StatCard label="Strongest" value={stats.best?.fullName || "—"} sub={`${stats.best?.value}%`} color="#34d399" />
          <StatCard label="Weakest" value={stats.worst?.fullName || "—"} sub={`${stats.worst?.value}%`} color="#f87171" />
          <StatCard label="Tasks" value={stats.totalTasks} sub={`${stats.totalPassed} passed`} color="#fbbf24" />
        </div>

        {/* Radar Chart */}
        <div style={{
          background: "rgba(255,255,255,0.02)",
          border: "1px solid rgba(255,255,255,0.06)",
          borderRadius: 16,
          padding: "28px 12px 12px",
          marginBottom: 28,
        }}>
          <ResponsiveContainer width="100%" height={480}>
            <RadarChart data={activeData} cx="50%" cy="50%" outerRadius="72%">
              <PolarGrid stroke="rgba(255,255,255,0.08)" />
              <PolarAngleAxis
                dataKey="name"
                tick={{
                  fill: "#8a8a9a", fontSize: 11,
                  fontFamily: "'JetBrains Mono', monospace",
                }}
              />
              <PolarRadiusAxis
                angle={90}
                domain={[0, 100]}
                tick={{ fill: "#4a4a5a", fontSize: 10 }}
                tickCount={5}
              />
              <Radar
                name={view === "domain" ? "Domain Score %" : "Skill Score %"}
                dataKey="value"
                stroke={view === "domain" ? "#7dd3fc" : "#a78bfa"}
                fill={view === "domain" ? "#7dd3fc" : "#a78bfa"}
                fillOpacity={0.15}
                strokeWidth={2}
                dot={{
                  r: 4,
                  fill: view === "domain" ? "#7dd3fc" : "#a78bfa",
                  stroke: "#0d0d1a",
                  strokeWidth: 2,
                }}
              />
              <Tooltip content={<CustomTooltip />} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        {/* Detail Table */}
        <div style={{
          background: "rgba(255,255,255,0.02)",
          border: "1px solid rgba(255,255,255,0.06)",
          borderRadius: 12,
          overflow: "hidden",
        }}>
          <div style={{
            padding: "14px 20px",
            borderBottom: "1px solid rgba(255,255,255,0.06)",
            fontSize: 12, fontWeight: 600, color: "#7a7a8a",
            textTransform: "uppercase", letterSpacing: 1,
            fontFamily: "'JetBrains Mono', monospace",
          }}>
            {view === "domain" ? "Domain" : "Skill"} Breakdown
          </div>
          {[...activeData].sort((a, b) => b.value - a.value).map((d, i) => (
            <div key={i} style={{
              display: "flex", alignItems: "center", gap: 12,
              padding: "10px 20px",
              borderBottom: "1px solid rgba(255,255,255,0.03)",
            }}>
              <div style={{ flex: 1, fontSize: 13, fontWeight: 500 }}>
                {d.fullName}
                {d.parent && (
                  <span style={{
                    fontSize: 10, color: PARENT_COLORS[d.parent] || "#6a6a7a",
                    marginLeft: 8, fontWeight: 600,
                  }}>
                    {d.parent}
                  </span>
                )}
              </div>
              <div style={{ width: 160, height: 6, background: "rgba(255,255,255,0.06)", borderRadius: 3, overflow: "hidden" }}>
                <div style={{
                  width: `${d.value}%`, height: "100%",
                  background: d.value >= 60 ? "#34d399" : d.value >= 35 ? "#fbbf24" : "#f87171",
                  borderRadius: 3,
                  transition: "width 0.5s ease",
                }} />
              </div>
              <div style={{
                width: 50, textAlign: "right", fontSize: 13,
                fontFamily: "'JetBrains Mono', monospace", fontWeight: 600,
                color: d.value >= 60 ? "#34d399" : d.value >= 35 ? "#fbbf24" : "#f87171",
              }}>
                {d.value}%
              </div>
              <div style={{
                width: 60, textAlign: "right", fontSize: 11,
                color: "#6a6a7a", fontFamily: "'JetBrains Mono', monospace",
              }}>
                {d.passed}/{d.tasks}
              </div>
            </div>
          ))}
        </div>

        {/* Footer */}
        <div style={{
          marginTop: 24, padding: "16px 0",
          borderTop: "1px solid rgba(255,255,255,0.06)",
          fontSize: 11, color: "#4a4a5a",
          fontFamily: "'JetBrains Mono', monospace",
        }}>
          Taxonomy: O*NET (U.S. Dept of Labor) • Framework: CMU/Stanford AI4Work
          {!inputData && " • Showing demo data — upload your tagged_results.json to see real scores"}
        </div>
      </div>
    </div>
  );
}
