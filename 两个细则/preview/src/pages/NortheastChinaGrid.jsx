import { useState, useMemo } from "react";
import {
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ReferenceLine, Area, AreaChart, ComposedChart, Bar,
  Line, ResponsiveContainer, Cell, ReferenceArea,
} from "recharts";

/* ═══════════════════════════════════════════════════════
   模拟数据生成
   ═══════════════════════════════════════════════════════ */
function generatePowerData() {
  const data = [];
  const Cap = 100; // MW（最大开机容量，用于参考）
  const rng = (s) => { const v = Math.sin(s) * 10000; return v - Math.floor(v); };
  let s = 73;

  for (let i = 0; i < 96; i++) {
    const hour = i * 0.25;
    const sunAngle = Math.max(0, Math.sin((hour - 6) * Math.PI / 12));
    const noise = (rng(s++) - 0.5) * 11;
    let actual = Math.max(0, sunAngle * 82 + noise);
    const predNoise = (rng(s++) - 0.5) * 13;
    let predicted = Math.max(0, sunAngle * 82 + predNoise * 0.55);

    // 注入异常：11:00-12:30 突发遮云
    if (i >= 44 && i <= 50) actual = actual * 0.20;

    const d = Math.abs(actual - predicted);
    // 中期：归一化基准 Ci（当时刻开机容量，光照越强越高）
    const Ci = Math.max(5, sunAngle * 88 + 6);
    // 超短期：归一化基准 p^s_i（用预测值代替），截断在1
    const ps = Math.max(1, predicted);
    const relDs = Math.min(d / ps, 1.0);

    const hh = Math.floor(hour);
    const mm = Math.round((hour % 1) * 60);
    data.push({
      index: i,
      hour: `${hh.toString().padStart(2, "0")}:${mm.toString().padStart(2, "0")}`,
      actual: +actual.toFixed(2),
      predicted: +predicted.toFixed(2),
      d: +d.toFixed(3),
      d2: +(d * d).toFixed(3),
      relDi2: +((d / Ci) ** 2).toFixed(6),
      relDs: +relDs.toFixed(4),
      isOutlier: i >= 44 && i <= 50,
    });
  }

  const n = data.length;
  // 中期 RMSE（用单点Ci归一化）
  const sumRMSE2 = data.reduce((a, x) => a + x.relDi2, 0);
  const rmse = Math.sqrt(sumRMSE2 / n);
  const accMid = +(Math.max(0, (1 - rmse)) * 100).toFixed(2);

  // 超短期 MAE（用p^s_i归一化，截断1）
  const sumMAE = data.reduce((a, x) => a + x.relDs, 0);
  const mae = sumMAE / n;
  const accUltra = +(Math.max(0, (1 - mae)) * 100).toFixed(2);

  return { data, rmse, mae, accMid, accUltra, Cap, n };
}

/* ═══════════════════════════════════════════════════════
   颜色 & 字体常量
   ═══════════════════════════════════════════════════════ */
const C = {
  bg: "#f5f5f7",
  card: "#ffffff",
  border: "#e5e7eb",
  text: "#1a1a2e",
  muted: "#6b7280",
  actual: "#059669",
  predicted: "#2563eb",
  devBar: "#d97706",
  devSqBar: "#dc2626",
  accent: "#7c3aed",
  grid: "#f0f0f0",
  red: "#dc2626",
  green: "#059669",
};
const MONO = "'JetBrains Mono', 'SF Mono', 'Menlo', monospace";
const SANS = "'Inter', -apple-system, sans-serif";

/* ═══════════════════════════════════════════════════════
   基础复用组件
   ═══════════════════════════════════════════════════════ */
function Section({ title, sub, children }) {
  return (
    <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: "22px 26px", marginBottom: 22 }}>
      <h2 style={{ fontSize: 15, fontWeight: 700, color: C.text, margin: 0, fontFamily: SANS }}>{title}</h2>
      {sub && <p style={{ fontSize: 12, color: C.muted, margin: "4px 0 0", lineHeight: 1.5, fontFamily: SANS }}>{sub}</p>}
      <div style={{ marginTop: 16 }}>{children}</div>
    </div>
  );
}

function Formula({ children }) {
  return (
    <div style={{ background: "#f8f9fc", border: `1px solid ${C.border}`, borderRadius: 7, padding: "12px 16px", fontFamily: MONO, fontSize: 12.5, color: C.text, lineHeight: 1.9, overflowX: "auto", margin: "10px 0" }}>
      {children}
    </div>
  );
}

function Tag({ color, children }) {
  return (
    <span style={{ display: "inline-block", background: color + "14", color, border: `1px solid ${color}30`, borderRadius: 4, padding: "0 5px", fontSize: 11, fontFamily: MONO, fontWeight: 600, margin: "0 1px" }}>
      {children}
    </span>
  );
}

function Stat({ label, value, sub, color }) {
  return (
    <div style={{ background: "#f8f9fc", borderRadius: 7, padding: "11px 14px", textAlign: "center", border: `1px solid ${C.border}` }}>
      <div style={{ fontSize: 10, color: C.muted, marginBottom: 4, fontFamily: MONO }}>{label}</div>
      <div style={{ fontSize: 19, fontWeight: 700, color, fontFamily: MONO }}>{value}</div>
      {sub && <div style={{ fontSize: 9.5, color: C.muted, marginTop: 3, fontFamily: MONO }}>{sub}</div>}
    </div>
  );
}

function Tip({ bg, border, color, children }) {
  return (
    <div style={{ marginTop: 12, padding: "10px 14px", background: bg, border: `1px solid ${border}`, borderRadius: 7, fontSize: 12, color, lineHeight: 1.75, fontFamily: SANS }}>
      {children}
    </div>
  );
}

function ChartTip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: "#fff", border: `1px solid ${C.border}`, borderRadius: 6, padding: "6px 10px", fontSize: 10.5, fontFamily: MONO, boxShadow: "0 2px 6px rgba(0,0,0,0.06)" }}>
      <div style={{ color: C.muted, marginBottom: 3 }}>{label}</div>
      {payload.map((p, i) => (
        <div key={i} style={{ color: p.color || p.stroke, marginBottom: 1 }}>
          {p.name}: <strong>{typeof p.value === "number" ? p.value.toFixed(3) : p.value}</strong>
        </div>
      ))}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════
   区块①：准确率计算可视化（切换中期RMSE / 超短期MAE）
   ═══════════════════════════════════════════════════════ */
function AccuracySection() {
  const [mode, setMode] = useState("mid");
  const { data, rmse, mae, accMid, accUltra, Cap, n } = useMemo(() => generatePowerData(), []);

  const isMid = mode === "mid";
  const acc = isMid ? accMid : accUltra;
  const errVal = isMid ? rmse : mae;
  const modeColor = isMid ? C.devSqBar : C.accent;

  return (
    <Section
      title="① 准确率计算：中期 RMSE vs 超短期 MAE"
      sub={`模拟光伏 · Cap=${Cap}MW · n=${n} · 11:00-12:30 注入突发遮云 · 东北三套公式各用不同误差度量`}
    >
      {/* 切换按钮 */}
      <div style={{ display: "flex", gap: 8, marginBottom: 14 }}>
        {[
          { k: "mid", label: "中期（RMSE，平方放大）", color: C.devSqBar },
          { k: "ultra", label: "超短期（MAE，线性截断）", color: C.accent },
        ].map(({ k, label, color }) => (
          <button
            key={k}
            onClick={() => setMode(k)}
            style={{
              padding: "4px 12px", fontSize: 10.5, fontFamily: MONO,
              fontWeight: mode === k ? 700 : 400,
              border: `1px solid ${mode === k ? color : C.border}`,
              background: mode === k ? color + "12" : "#fff",
              color: mode === k ? color : C.muted,
              borderRadius: 5, cursor: "pointer",
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {/* 主曲线 */}
      <div style={{ fontSize: 10.5, color: C.muted, fontFamily: MONO, marginBottom: 4 }}>实际功率 vs 预测功率（MW）</div>
      <div style={{ width: "100%", height: 210 }}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 6, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} />
            <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} interval={7} stroke={C.grid} />
            <YAxis tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} stroke={C.grid}
              label={{ value: "MW", angle: -90, position: "insideLeft", style: { fill: C.muted, fontSize: 9 } }} />
            <Tooltip content={<ChartTip />} />
            <Legend wrapperStyle={{ fontSize: 10.5, fontFamily: MONO }} />
            <ReferenceArea x1="11:00" x2="12:45" fill="#fef2f2" fillOpacity={0.9}
              label={{ value: "⬇ 遮云", position: "insideTop", style: { fill: "#b91c1c", fontSize: 9, fontFamily: MONO } }} />
            <Line type="monotone" dataKey="actual" name={isMid ? "实际 P_Pi" : "实际 p^t_i"} stroke={C.actual} strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="predicted" name={isMid ? "预测 P_Mi" : "预测均值 p^s_i"} stroke={C.predicted} strokeWidth={1.8} strokeDasharray="5 3" dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* 偏差对比柱状图 */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginTop: 16 }}>
        <div>
          <div style={{ fontSize: 10, color: C.devBar, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>
            |di| — 线性偏差{isMid ? "（无平方放大基准）" : "（MAE分子基础）"}
          </div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={false} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7, fontFamily: MONO }} stroke={C.grid} />
                <Bar dataKey="d" name="|di|" barSize={3}>
                  {data.map((row, i) => (
                    <Cell key={i} fill={row.isOutlier ? C.red : C.devBar} fillOpacity={row.isOutlier ? 0.9 : 0.5} />
                  ))}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div>
          <div style={{ fontSize: 10, color: modeColor, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>
            {isMid ? "di² — RMSE平方放大（中期实际使用）" : "p′ei — MAE相对误差·截断1（超短期）"}
          </div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={false} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7, fontFamily: MONO }} stroke={C.grid} />
                <Bar dataKey={isMid ? "d2" : "relDs"} name={isMid ? "di²" : "p′ei"} barSize={3}>
                  {data.map((row, i) => (
                    <Cell key={i} fill={row.isOutlier ? C.red : modeColor} fillOpacity={row.isOutlier ? 0.9 : 0.45} />
                  ))}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* 指标卡 */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginTop: 14 }}>
        <Stat
          label={isMid ? "RMSE 误差" : "MAE 误差"}
          value={`${(errVal * 100).toFixed(2)}%`}
          sub={isMid ? "√(Σ(d/Ci)²/n)" : "Σmin(d/ps,1)/n"}
          color={modeColor}
        />
        <Stat
          label={isMid ? "中期准确率 C_Ri" : "超短期准确率 A"}
          value={`${acc.toFixed(1)}%`}
          sub={isMid ? "1 − RMSE" : "(1 − MAE)×100%"}
          color={acc >= (isMid ? 70 : 85) ? C.green : C.red}
        />
        <Stat label="及格线（光伏）" value={isMid ? "70%" : "85%"} sub="东北标准" color={C.muted} />
      </div>

      {/* 公式展示 */}
      {isMid ? (
        <Formula>
          <div>
            中期：<Tag color={C.devSqBar}>C_Ri</Tag> = 1 −
            {" "}√[{" "}<Tag color={C.accent}>1/n</Tag> · Σ(
            ({" "}<Tag color={C.actual}>P_Pi</Tag> − <Tag color={C.predicted}>P_Mi</Tag>) /{" "}
            <Tag color={C.devBar}>Ci</Tag> )²]
          </div>
          <div style={{ marginTop: 6, fontSize: 11, color: C.muted }}>
            <Tag color={C.actual}>P_Pi</Tag> i时刻实际功率　
            <Tag color={C.predicted}>P_Mi</Tag> i时刻预测功率　
            <Tag color={C.devBar}>Ci</Tag> i时刻开机容量（随时变化）　
            <Tag color={C.accent}>n</Tag> 样本个数
          </div>
          <div style={{ marginTop: 4, fontSize: 11, color: C.muted }}>月准确率 C = (1/n)·Σ C_Ri　（多日算术平均）</div>
        </Formula>
      ) : (
        <Formula>
          <div>
            超短期：<Tag color={C.accent}>A</Tag> = (1 −{" "}
            <Tag color={C.accent}>1/n</Tag> · Σ{" "}
            <Tag color={C.devBar}>p′_ei</Tag>) × 100%
          </div>
          <div style={{ marginTop: 5, color: C.muted, fontSize: 11 }}>
            <Tag color={C.devBar}>p′_ei</Tag> = |{" "}
            <Tag color={C.predicted}>p^s_i</Tag> − <Tag color={C.actual}>p^t_i</Tag> | / <Tag color={C.predicted}>p^s_i</Tag>
            {" "}，当 p′_ei ≥ 1 时取 1
          </div>
          <div style={{ marginTop: 4, fontSize: 11, color: C.muted }}>
            <Tag color={C.predicted}>p^s_i</Tag> 超短期16次单点预测的均值　
            <Tag color={C.actual}>p^t_i</Tag> 实际功率　
            <Tag color={C.accent}>n</Tag> 预报点数
          </div>
        </Formula>
      )}

      <Tip
        bg={isMid ? "#fef2f2" : "#f5f3ff"}
        border={isMid ? "#fecaca" : "#ddd6fe"}
        color={isMid ? "#991b1b" : "#5b21b6"}
      >
        {isMid ? (
          <><strong>中期RMSE的平方放大效应：</strong>右图柱中，遮云区间（红色）因 di² 被急剧放大，远大于正常区间。关键特点：归一化基准是单点时刻的开机容量 <strong>Ci</strong>，而非固定装机容量——晴天高出力时 Ci 更大，要求相对宽松；阴天 Ci 小，要求严格。</>
        ) : (
          <><strong>超短期MAE的线性截断特性：</strong>右图用相对误差 p′_ei，无平方放大，异常区间仍为红色但不会无限放大。<strong>截断规则</strong>（≥1取1）保护夜间或极小预测值时段不被虚高误差拖垮。16次滚动预报先取均值再算准确率，降低单次突发波动影响。</>
        )}
      </Tip>
    </Section>
  );
}

/* ═══════════════════════════════════════════════════════
   区块②：三种预测参数对比表
   ═══════════════════════════════════════════════════════ */
function CompTable() {
  const rows = [
    ["预测时域", "日前至第10日（240h）", "次日起前3日（72h）", "15min ~ 4h"],
    ["上报频率", "每日一次", "每日一次", "每15分钟滚动上报"],
    ["误差度量方式", "RMSE（均方根误差）", "带外偏差电量 Q_devi", "MAE（平均绝对误差）"],
    ["归一化基准", "单点时刻开机容量 Ci", "无（直接算电量）", "单点预测值 p^s_i（截断1）"],
    ["多报/多点汇总", "多日准确率算术平均", "前3日偏差电量算术平均", "16次预测取均值 → 算一次准确率"],
    ["及格线（风电）", "70%", "±25%/27%/30%误差带", "80%"],
    ["及格线（光伏）", "70%", "±20%/22%/25%误差带", "85%"],
    ["考核系数", "0.02分/万千瓦·百分点", "0.02分/万千瓦时", "0.02分/万千瓦·百分点"],
    ["漏报考核系数", "0.1分/万千瓦·百分点", "0.1分/万千瓦·百分点", "0.1分/万千瓦·百分点"],
  ];
  // 高亮行：误差度量、汇总方式
  const hlRows = [2, 3, 4];
  const colColors = [C.muted, C.accent, C.devSqBar, C.predicted];

  return (
    <Section title="② 三种预测周期参数对比" sub="东北三类考核采用完全不同的误差度量和罚款路径，是全国差异最大的网区之一">
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr>
              {["参数", "中期", "短期", "超短期"].map((h, j) => (
                <th
                  key={j}
                  style={{
                    padding: "8px 10px", fontSize: 10.5, fontWeight: 700, fontFamily: MONO,
                    textAlign: j === 0 ? "left" : "center",
                    borderBottom: `2px solid ${C.border}`,
                    color: colColors[j],
                  }}
                >{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} style={{ background: hlRows.includes(i) ? "#fffbf0" : i % 2 ? "#f9fafb" : "transparent" }}>
                {r.map((c, j) => (
                  <td
                    key={j}
                    style={{
                      padding: "7px 10px",
                      fontSize: j === 0 ? 10.5 : 11,
                      fontFamily: MONO,
                      color: j === 0 ? C.muted : hlRows.includes(i) ? colColors[j] || C.text : C.text,
                      fontWeight: j === 0 || hlRows.includes(i) ? 600 : 400,
                      textAlign: j === 0 ? "left" : "center",
                      borderBottom: `1px solid ${C.border}`,
                    }}
                  >{c}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <Tip bg="#fffbeb" border="#fde68a" color="#92400e">
        <strong>东北三大核心差异：</strong>①&nbsp;<strong>短期不算准确率</strong>，改用"超出规定误差带的绝对电量积分"直接考核，是东北独有设计；
        ②&nbsp;<strong>超短期16次预报先取均值</strong>，再算单次准确率（超100%截断），汇总方式与华北、华东均不同；
        ③&nbsp;<strong>中期用单点Ci归一化</strong>而非固定装机容量，晴天高出力时归一化分母更大，误差容忍度随出力条件动态变化。
      </Tip>
    </Section>
  );
}

/* ═══════════════════════════════════════════════════════
   区块③：罚款计算器
   ═══════════════════════════════════════════════════════ */
function PenaltyCalc() {
  const [scene, setScene] = useState("pv_ultra");
  const [acc, setAcc] = useState(80);
  const [cap, setCap] = useState(10);   // 万千瓦
  const [qdevi, setQdevi] = useState(8); // 万千瓦时（月均）

  const cfgs = {
    pv_mid:     { label: "光伏·中期",    tgt: 70,   type: "acc",   color: C.accent },
    pv_short:   { label: "光伏·短期",    tgt: null, type: "qdevi", color: C.devSqBar },
    pv_ultra:   { label: "光伏·超短期",  tgt: 85,   type: "acc",   color: C.predicted },
    wind_mid:   { label: "风电·中期",    tgt: 70,   type: "acc",   color: C.accent },
    wind_short: { label: "风电·短期",    tgt: null, type: "qdevi", color: C.devSqBar },
    wind_ultra: { label: "风电·超短期",  tgt: 80,   type: "acc",   color: C.predicted },
  };

  const cfg = cfgs[scene];
  const isQdevi = cfg.type === "qdevi";

  const gap = isQdevi ? 0 : Math.max(0, cfg.tgt - acc);
  // 罚款公式：中期/超短期 = gap × Cap × 0.02 × 1000元；短期 = Qdevi × 0.02 × 1000元
  const totalFee = isQdevi
    ? qdevi * 0.02 * 1000
    : gap * cap * 0.02 * 1000;
  // 月度封顶：额定容量 × 10分/万千瓦 × 1000元
  const capMax = cap * 10 * 1000;
  const feeCapped = Math.min(totalFee, capMax);

  const curve = useMemo(() => {
    if (isQdevi) {
      return Array.from({ length: 41 }, (_, i) => {
        const q = +(i * 0.5).toFixed(1);
        return { x: q, penalty: +(q * 0.02 * 1000).toFixed(1) };
      });
    }
    const start = Math.max(0, cfg.tgt - 30);
    const result = [];
    for (let a = start; a <= cfg.tgt + 0.1; a += 0.5) {
      const g = Math.max(0, cfg.tgt - a);
      result.push({ x: +a.toFixed(1), penalty: +(g * cap * 0.02 * 1000).toFixed(1) });
    }
    return result;
  }, [scene, cap, isQdevi, cfg.tgt]);

  const sliders = isQdevi
    ? [
        { l: "月均带外偏差电量 Q_devi", v: qdevi, s: setQdevi, min: 0, max: 20, step: 0.1, fmt: (v) => `${v.toFixed(1)} 万千瓦时`, ac: C.devSqBar },
        { l: "装机容量 Cap（万千瓦）", v: cap, s: setCap, min: 1, max: 50, step: 1, fmt: (v) => `${v} 万千瓦`, ac: C.text },
      ]
    : [
        { l: `准确率 λ（及格 ${cfg.tgt}%）`, v: acc, s: setAcc, min: Math.max(0, cfg.tgt - 30), max: cfg.tgt, step: 0.1, fmt: (v) => `${v.toFixed(1)}%`, ac: cfg.color },
        { l: "装机容量 Cap（万千瓦）", v: cap, s: setCap, min: 1, max: 50, step: 1, fmt: (v) => `${v} 万千瓦`, ac: C.text },
      ];

  return (
    <Section title="③ 考核费用计算器（每分1000元）" sub="东北统一折算：考核分 × 1000元 · 月度封顶：额定容量 × 10000元/万千瓦">
      {/* 场景切换 */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 16 }}>
        {Object.entries(cfgs).map(([k, v]) => (
          <button
            key={k}
            onClick={() => {
              setScene(k);
              if (v.type === "acc" && acc >= v.tgt) setAcc(v.tgt - 5);
            }}
            style={{
              padding: "4px 10px", fontSize: 10.5, fontFamily: MONO,
              fontWeight: scene === k ? 700 : 400,
              border: `1px solid ${scene === k ? v.color : C.border}`,
              background: scene === k ? v.color + "12" : "#fff",
              color: scene === k ? v.color : C.muted,
              borderRadius: 5, cursor: "pointer",
            }}
          >
            {v.label}
          </button>
        ))}
      </div>

      {/* 滑块 */}
      {sliders.map((x, i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <div style={{ fontSize: 10.5, color: C.muted, fontFamily: MONO, width: 160, flexShrink: 0 }}>{x.l}</div>
          <input
            type="range" min={x.min} max={x.max} step={x.step} value={x.v}
            onChange={(e) => x.s(parseFloat(e.target.value))}
            style={{ flex: 1, accentColor: x.ac }}
          />
          <div style={{ fontSize: 12, color: C.text, fontFamily: MONO, fontWeight: 700, width: 110, textAlign: "right" }}>{x.fmt(x.v)}</div>
        </div>
      ))}

      {/* 指标卡 */}
      <div style={{ display: "grid", gridTemplateColumns: isQdevi ? "1fr 1fr 1fr" : "1fr 1fr 1fr 1fr", gap: 10, margin: "16px 0" }}>
        {!isQdevi && (
          <Stat label="准确率缺口" value={`${gap.toFixed(1)}%`} sub="λ目标 − λ实际" color={gap > 0 ? C.red : C.green} />
        )}
        {isQdevi ? (
          <Stat label="月均带外电量" value={`${qdevi.toFixed(1)}`} sub="万千瓦时" color={C.devSqBar} />
        ) : (
          <Stat label="考核分数" value={`${(gap * cap * 0.02).toFixed(2)}`} sub="分" color={C.accent} />
        )}
        <Stat label="考核费用" value={`¥${totalFee.toFixed(0)}`} color={totalFee > 0 ? C.red : C.green} />
        <Stat label="月度封顶后" value={`¥${feeCapped.toLocaleString("zh-CN", { maximumFractionDigits: 0 })}`} sub={`上限 ¥${capMax.toLocaleString()}`} color={totalFee >= capMax ? C.devSqBar : C.green} />
      </div>

      {/* 面积图 */}
      <div style={{ width: "100%", height: 190 }}>
        <ResponsiveContainer>
          <AreaChart data={curve} margin={{ top: 6, right: 16, left: 0, bottom: 18 }}>
            <CartesianGrid stroke={C.grid} />
            <XAxis
              dataKey="x"
              tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }}
              stroke={C.grid}
              label={{ value: isQdevi ? "带外电量 Q_devi（万千瓦时）" : "准确率 λ（%）", position: "insideBottom", offset: -10, style: { fill: C.muted, fontSize: 9 } }}
            />
            <YAxis
              tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }}
              stroke={C.grid}
              label={{ value: "考核费用（元）", angle: -90, position: "insideLeft", style: { fill: C.muted, fontSize: 9 } }}
            />
            <Tooltip
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const p = payload[0]?.payload;
                return (
                  <div style={{ background: "#fff", border: `1px solid ${C.border}`, borderRadius: 5, padding: "5px 9px", fontSize: 10.5, fontFamily: MONO, boxShadow: "0 1px 4px rgba(0,0,0,0.06)" }}>
                    <div style={{ color: C.muted }}>{isQdevi ? `Q=${p?.x} 万千瓦时` : `λ=${p?.x}%`}</div>
                    <div style={{ color: C.red, fontWeight: 700 }}>¥{p?.penalty?.toFixed(0)}</div>
                  </div>
                );
              }}
            />
            {!isQdevi && (
              <>
                <ReferenceLine x={acc} stroke={cfg.color} strokeDasharray="4 3" strokeWidth={2} />
                <ReferenceLine
                  x={cfg.tgt}
                  stroke={C.green}
                  strokeDasharray="4 3"
                  strokeWidth={1}
                  label={{ value: `及格 ${cfg.tgt}%`, position: "insideTopLeft", style: { fill: C.green, fontSize: 8.5, fontFamily: MONO } }}
                />
              </>
            )}
            {isQdevi && (
              <ReferenceLine x={qdevi} stroke={C.devSqBar} strokeDasharray="4 3" strokeWidth={2} />
            )}
            <Area type="monotone" dataKey="penalty" stroke={C.red} fill={C.red} fillOpacity={0.08} strokeWidth={2} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* 公式代入 */}
      <Formula>
        {isQdevi ? (
          <>
            <div>短期考核费用 = <Tag color={C.devSqBar}>Q_devi月均</Tag> × 0.02 × 1000</div>
            <div style={{ marginTop: 5, fontSize: 10.5, color: C.muted }}>
              = {qdevi.toFixed(1)} 万千瓦时 × 20 = <span style={{ color: C.red, fontWeight: 700 }}>¥{totalFee.toFixed(0)}</span>
            </div>
            <div style={{ marginTop: 4, fontSize: 10.5, color: C.muted }}>
              Q_devi = ∫|p′_i − (1 ± p_ei0)·p^f_i| dt　（带外偏差电量月均值，万千瓦时）
            </div>
          </>
        ) : (
          <>
            <div>
              考核费用 = (<Tag color={C.green}>λ目标</Tag> − <Tag color={C.red}>λ实际</Tag>) ×{" "}
              <Tag color={C.text}>Cap</Tag> × 0.02 × 1000
            </div>
            <div style={{ marginTop: 5, fontSize: 10.5, color: C.muted }}>
              = ({cfg.tgt}% − {acc.toFixed(1)}%) × {cap} 万千瓦 × 20
              = <span style={{ color: C.red, fontWeight: 700 }}>¥{totalFee.toFixed(0)}</span>
            </div>
          </>
        )}
        <div style={{ marginTop: 5, fontSize: 10.5, color: C.muted }}>
          月度封顶：<Tag color={C.accent}>Cap</Tag> × 10 分/万千瓦 × 1000元/分
          = <span style={{ color: C.accent, fontWeight: 700 }}>¥{capMax.toLocaleString()}</span>
          {totalFee >= capMax && <span style={{ color: C.devSqBar, marginLeft: 8 }}>⚠ 已触顶</span>}
        </div>
      </Formula>

      <Tip bg="#fef2f2" border="#fecaca" color="#991b1b">
        <strong>东北罚款的独特机制：</strong>统一以"每分1000元"折算，与华北"考核电量×电价"体系完全不同。
        短期不依赖准确率，而依赖带外偏差电量积分，灵活但计算复杂。
        月度封顶为额定容量×10000元/万千瓦，三类考核分合并计算上限。
      </Tip>
    </Section>
  );
}

/* ═══════════════════════════════════════════════════════
   区块④：漏报考核 & 免考核情形
   ═══════════════════════════════════════════════════════ */
function Misc() {
  return (
    <Section title="④ 漏报考核 & 免考核情形">
      <div style={{ fontSize: 12, fontWeight: 600, color: C.text, fontFamily: SANS, marginBottom: 8 }}>漏报考核</div>
      <table style={{ width: "100%", borderCollapse: "collapse", marginBottom: 18 }}>
        <thead>
          <tr>
            {["情形", "考核公式"].map((h, j) => (
              <th
                key={j}
                style={{ padding: "7px 10px", fontSize: 10.5, fontWeight: 600, fontFamily: MONO, textAlign: "left", borderBottom: `2px solid ${C.border}`, color: C.muted }}
              >{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[
            ["中期/短期/超短期漏报", "考核费用 = (100% − 报送率) × Cap × 0.1 × 1000元"],
            ["漏报考核系数", "0.1 分/万千瓦·百分点（高于准确率考核系数 0.02）"],
            ["报送率及格线（三类）", "100%（须全量上报，任何漏报均触发考核）"],
          ].map((r, i) => (
            <tr key={i} style={{ background: i % 2 ? "#f9fafb" : "transparent" }}>
              {r.map((c, j) => (
                <td
                  key={j}
                  style={{ padding: "7px 10px", fontSize: 11, fontFamily: MONO, color: j === 0 ? C.text : C.muted, borderBottom: `1px solid ${C.border}`, fontWeight: j === 0 ? 600 : 400 }}
                >{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>

      <Formula>
        <div>
          漏报费用 = (100% − <Tag color={C.devBar}>报送率</Tag>) × <Tag color={C.text}>Cap</Tag> × 0.1 × 1000
        </div>
        <div style={{ marginTop: 4, fontSize: 11, color: C.muted }}>
          <Tag color={C.devBar}>报送率</Tag> 实际上报次数/应上报次数　
          <Tag color={C.text}>Cap</Tag> 额定容量（万千瓦）
        </div>
      </Formula>

      <div style={{ fontSize: 12, fontWeight: 600, color: C.text, fontFamily: SANS, marginBottom: 8, marginTop: 16 }}>免考核情形</div>
      {[
        ["🌪️", "自然灾害", "台风、洪水、地震等不可抗力"],
        ["📅", "并网初期", "风电场、光伏电站并网 90 日内"],
        ["🔧", "计划检修", "经调度机构同意的功率预测系统计划检修"],
        ["📋", "非自身原因", "其他非风电场、光伏电站自身原因"],
        ["🔋", "超短期10%豁免", "当预测功率、可用功率、实发功率均 < 额定容量×10%，该时段不予考核"],
      ].map(([ico, tag, txt], i) => (
        <div
          key={i}
          style={{ display: "flex", alignItems: "flex-start", gap: 9, padding: "8px 12px", background: "#f0fdf4", border: "1px solid #bbf7d0", borderRadius: 6, fontSize: 11.5, fontFamily: SANS, color: "#166534", marginBottom: 5 }}
        >
          <span style={{ fontSize: 15, flexShrink: 0, marginTop: 1 }}>{ico}</span>
          <div>
            <span style={{ fontWeight: 700, marginRight: 6 }}>{tag}：</span>
            {txt}
          </div>
        </div>
      ))}

      <Tip bg="#f0f9ff" border="#bae6fd" color="#075985">
        <strong>超短期10%豁免规则（东北特有）：</strong>预测功率、可用功率、实发功率三者同时低于额定容量10%时，该时段不纳入超短期考核——有效规避夜间弱光时段分母极小导致的虚高相对误差。
        此规则在华北、华东文件中均未出现，是东北考核机制的重要保护条款。
      </Tip>
    </Section>
  );
}

/* ═══════════════════════════════════════════════════════
   主组件入口
   ═══════════════════════════════════════════════════════ */
export default function App() {
  return (
    <div style={{ background: C.bg, minHeight: "100vh", padding: "24px 16px", fontFamily: SANS }}>
      <div style={{ maxWidth: 720, margin: "0 auto" }}>
        <div style={{ marginBottom: 22 }}>
          <h1 style={{ fontSize: 18, fontWeight: 800, color: C.text, margin: 0, fontFamily: SANS }}>
            东北电网 · 光伏功率预测考核机制
          </h1>
          <p style={{ fontSize: 11.5, color: C.muted, margin: "5px 0 0" }}>
            黑龙江 · 吉林 · 辽宁 · 蒙东（赤峰 通辽 兴安盟 呼伦贝尔）
            · 三种周期采用完全不同的误差度量体系
          </p>
        </div>
        <AccuracySection />
        <CompTable />
        <PenaltyCalc />
        <Misc />
      </div>
    </div>
  );
}
