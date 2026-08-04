import React, { useState, useMemo } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, Area, AreaChart, ComposedChart, Bar, ResponsiveContainer, Cell, ReferenceArea } from "recharts";

// 依据南方区域细则 [cite: 90, 97, 100] 生成模拟数据
function generatePowerData() {
  const data = [];
  const Cap = 100; // 装机容量 [cite: 85, 100]
  const threshold = 0.2 * Cap; // 0.2Cap 分段基准 
  
  const rng = (s) => { s = Math.sin(s) * 10000; return s - Math.floor(s); };
  let s = 42;

  for (let i = 0; i < 96; i++) {
    const hour = i * 0.25;
    // 光伏正弦包络模拟 [建议意图：可视化学习]
    const sunAngle = Math.max(0, Math.sin((hour - 6) * Math.PI / 12));
    const cloudNoise = (rng(s++) - 0.5) * 8;
    let actual = Math.max(0, sunAngle * 85 + cloudNoise);
    let predError = (rng(s++) - 0.5) * 10 + Math.sin(i * 0.4) * 2;
    let predicted = Math.max(0, sunAngle * 85 + predError);

    // 注入异常偏差：11:00-12:30 突发遮云 (i=44..50)
    if (i >= 44 && i <= 50) {
      actual = actual * 0.3; 
    }

    // 南方区域 RMSE 基准逻辑：max(PMi, 0.2*Cap) [cite: 97]
    const denominator = Math.max(actual, threshold);
    const dev = (actual - predicted) / denominator;
    const absDev = Math.abs(dev);
    const devSq = dev * dev;

    const hh = Math.floor(hour);
    const mm = Math.round((hour % 1) * 60);
    data.push({
      index: i,
      hour: `${hh.toString().padStart(2,'0')}:${mm.toString().padStart(2,'0')}`,
      actual: Math.round(actual * 100) / 100,
      predicted: Math.round(predicted * 100) / 100,
      absDev: Math.round(absDev * 10000) / 10000,
      devSq: Math.round(devSq * 100000) / 100000,
      isOutlier: i >= 44 && i <= 50,
      isLowPower: actual < 0.1 * Cap, // 低出力免考核判断 [cite: 103]
    });
  }

  // 计算 RMSE 准确率 [cite: 97]
  const validData = data.filter(d => !d.isLowPower); // 排除极低出力 [cite: 103]
  const n = validData.length;
  const sumDevSq = validData.reduce((a, d) => a + d.devSq, 0);
  const rmse = Math.sqrt(sumDevSq / n);
  const acc = (1 - rmse) * 100;

  return { data, acc, Cap, n, threshold };
}

// 视觉规范常量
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
};

const MONO = "'JetBrains Mono', 'SF Mono', 'Menlo', monospace";
const SANS = "'Inter', -apple-system, sans-serif";

// 复用组件
const Section = ({ title, sub, children }) => (
  <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: "22px 26px", marginBottom: 22 }}>
    <h2 style={{ fontSize: 15, fontWeight: 700, color: C.text, margin: 0, fontFamily: SANS }}>{title}</h2>
    {sub && <p style={{ fontSize: 12, color: C.muted, margin: "4px 0 0", lineHeight: 1.5, fontFamily: SANS }}>{sub}</p>}
    <div style={{ marginTop: 16 }}>{children}</div>
  </div>
);

const Formula = ({ children }) => (
  <div style={{ background: "#f8f9fc", border: `1px solid ${C.border}`, borderRadius: 7, padding: "12px 16px", fontFamily: MONO, fontSize: 12, color: C.text, lineHeight: 1.8, overflowX: "auto", margin: "10px 0" }}>
    {children}
  </div>
);

const Tag = ({ color, children }) => (
  <span style={{ display: "inline-block", background: color + "14", color, border: `1px solid ${color}30`, borderRadius: 4, padding: "0 5px", fontSize: 11, fontFamily: MONO, fontWeight: 600, margin: "0 2px" }}>{children}</span>
);

const Stat = ({ label, value, sub, color }) => (
  <div style={{ background: "#f8f9fc", borderRadius: 7, padding: "11px 14px", textAlign: "center", border: `1px solid ${C.border}` }}>
    <div style={{ fontSize: 10, color: C.muted, marginBottom: 4, fontFamily: MONO }}>{label}</div>
    <div style={{ fontSize: 19, fontWeight: 700, color, fontFamily: MONO }}>{value}</div>
    {sub && <div style={{ fontSize: 9, color: C.muted, marginTop: 3, fontFamily: MONO }}>{sub}</div>}
  </div>
);

const Tip = ({ bg, border, color, children }) => (
  <div style={{ marginTop: 12, padding: "10px 14px", background: bg, border: `1px solid ${border}`, borderRadius: 7, fontSize: 11.5, color, lineHeight: 1.6, fontFamily: SANS }}>
    {children}
  </div>
);

// 区块①：准确率计算可视化
function RMSESection() {
  const { data, acc, Cap, threshold } = useMemo(() => generatePowerData(), []);

  return (
    <Section title="① 准确率计算：南方区域 RMSE 分段机制" sub="实际功率 vs 预测功率 · 异常遮云注入 · 0.2Cap 分段分母 ">
      <div style={{ width: "100%", height: 210 }}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} interval={11} />
            <YAxis tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} />
            <Tooltip contentStyle={{ fontSize: 10, fontFamily: MONO, borderRadius: 6, border: `1px solid ${C.border}`, boxShadow: "0 2px 8px rgba(0,0,0,0.1)" }} />
            <ReferenceArea x1="11:00" x2="12:45" fill="#fef2f2" label={{ value: "突发遮云", position: "insideTop", fill: C.devSqBar, fontSize: 10, fontFamily: SANS }} />
            <ReferenceLine y={threshold} stroke={C.muted} strokeDasharray="3 3" label={{ value: "0.2Cap", position: "right", fill: C.muted, fontSize: 8 }} />
            <Line type="monotone" dataKey="actual" name="实际 PMi" stroke={C.actual} strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="predicted" name="预测 PPi" stroke={C.predicted} strokeWidth={1.5} strokeDasharray="5 5" dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, marginTop: 16 }}>
        <div>
          <div style={{ fontSize: 10, color: C.devBar, fontFamily: MONO, marginBottom: 4 }}>线性偏差 |dev| / 基准</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <BarChart data={data}>
                <CartesianGrid stroke={C.grid} vertical={false} />
                <XAxis dataKey="hour" hide />
                <YAxis tick={{ fontSize: 8 }} />
                <Bar dataKey="absDev">
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.devSqBar : C.devBar} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 10, color: C.devSqBar, fontFamily: MONO, marginBottom: 4 }}>平方放大 (dev/基准)²</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <BarChart data={data}>
                <CartesianGrid stroke={C.grid} vertical={false} />
                <XAxis dataKey="hour" hide />
                <YAxis tick={{ fontSize: 8 }} />
                <Bar dataKey="devSq">
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.devSqBar : "#fecaca"} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginTop: 14 }}>
        <Stat label="装机容量 Cap" value={`${Cap} MW`} sub="归一化基准之一" color={C.text} />
        <Stat label="当前准确率" value={`${acc.toFixed(2)}%`} sub="1 - RMSE" color={acc > 70 ? C.actual : C.devSqBar} />
        <Stat label="免考核点" value="Pn < 10%" sub="不计入统计" color={C.muted} />
      </div>

      <Formula>
        λ = (1 - <span style={{color:C.devSqBar}}>√</span>( <Tag color={C.accent}>1/n</Tag> · Σ ( (<Tag color={C.actual}>PMi</Tag> - <Tag color={C.predicted}>PPi</Tag>) / <Tag color="#000">max(PMi, 0.2Cap)</Tag> )<span style={{color:C.devSqBar}}>²</span> )) × 100%
      </Formula>
    </Section>
  );
}

// 区块②：三种预测参数对比表
function CompTable() {
  const rows = [
    ["预测时域", "未来 240h", "日前", "15min-4h"],
    ["上报频率", "每日 9时前", "随中期报送", "每 15min"],
    ["PPi 含义", "4日前预测值", "日前预测值", "16次预测均值 ⬅"],
    ["λ 汇总方式", "按日统计/月考核", "按日统计/月考核", "按日统计/月考核"],
    ["及格线 (光伏)", "45% ", "65% ", "70% "],
    ["及格线 (风电)", "文件未明确", "文件未明确", "文件未明确"],
    ["考核系数 T", "0.2 小时 [cite: 88]", "1 小时 ", "1 小时 "],
    ["省份系数 Ax", "A2 = 1 [cite: 364]", "A3 = 0.2 [cite: 364]", "A4 = 0.2 [cite: 364]"],
  ];

  return (
    <Section title="② 三种预测参数对比 (南方区域)" sub="超短期采用均值预测 PPi，且考核强度(T×Ax)显著不同 [cite: 71, 98]">
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11, fontFamily: MONO }}>
        <thead>
          <tr style={{ borderBottom: `2px solid ${C.border}`, textAlign: "left" }}>
            <th style={{ padding: "8px 4px", color: C.muted }}>维度</th>
            <th style={{ color: C.accent }}>中期</th>
            <th style={{ color: C.predicted }}>短期</th>
            <th style={{ color: C.actual }}>超短期</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} style={{ borderBottom: `1px solid ${C.grid}`, background: i % 2 ? "#fafafa" : "#fff" }}>
              <td style={{ padding: "8px 4px", color: C.muted, fontWeight: 600 }}>{r[0]}</td>
              <td style={{ padding: "8px 4px" }}>{r[1]}</td>
              <td style={{ padding: "8px 4px" }}>{r[2]}</td>
              <td style={{ padding: "8px 4px", color: i===2 ? C.devSqBar : C.text, fontWeight: i===2 ? 700 : 400 }}>{r[3]}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Tip bg="#eff6ff" border="#bfdbfe" color="#1e40af">
        <strong>核心逻辑：</strong>超短期 PPi 是 i 时刻前 4 小时内 16 次预测的算术平均值 。虽然基准小时 T 增加，但南方区域 Ax 系数将短期/超短期的权重降低至 0.2 [cite: 364]。
      </Tip>
    </Section>
  );
}

// 区块③：罚款计算器
function PenaltyCalc() {
  const [pt, setPt] = useState("pv_short");
  const [acc, setAcc] = useState(60);
  const [cap, setCap] = useState(100);
  const [price, setPrice] = useState(450);

  const cfgs = {
    pv_mid: { tgt: 45, t: 0.2, a: 1.0, lbl: "光伏·中期", c: C.accent },
    pv_short: { tgt: 65, t: 1.0, a: 0.2, lbl: "光伏·短期", c: C.predicted },
    pv_ultra: { tgt: 70, t: 1.0, a: 0.2, lbl: "光伏·超短期", c: C.actual },
    wt_mid: { tgt: 45, t: 0.2, a: 1.0, lbl: "风电(估)·中", c: C.accent }, // 风电参数在附件4未列出，沿用光伏作为占位
    wt_short: { tgt: 65, t: 1.0, a: 0.2, lbl: "风电(估)·短", c: C.predicted },
    wt_ultra: { tgt: 70, t: 1.0, a: 0.2, lbl: "风电(估)·超", c: C.actual },
  };

  const cfg = cfgs[pt];
  const gap = Math.max(0, cfg.tgt - acc);
  // 考核电量 = (及格线 - 实际) * 装机 * T * Ax [cite: 88, 94, 101]
  const penaltyKWh = (gap / 100) * cap * cfg.t * cfg.a;
  const daily = penaltyKWh * price;

  const curve = [];
  for (let x = cfg.tgt - 20; x <= cfg.tgt + 5; x += 1) {
    curve.push({ x, y: Math.max(0, (cfg.tgt - x)/100) * cap * cfg.t * cfg.a * price });
  }

  return (
    <Section title="③ 考核电量计算器" sub="南方区域采用装机容量考核 · 区域系数调节 [cite: 88, 364]">
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 16 }}>
        {Object.entries(cfgs).map(([k, v]) => (
          <button key={k} onClick={() => setPt(k)} style={{ padding: "4px 8px", fontSize: 10, fontFamily: MONO, borderRadius: 4, border: `1px solid ${pt===k?v.c:C.border}`, background: pt===k?v.c+"10":"#fff", color: pt===k?v.c:C.muted, cursor: "pointer" }}>{v.lbl}</button>
        ))}
      </div>

      <div style={{ spaceY: 10 }}>
        {[
          { l: "准确率 λ (%)", v: acc, s: setAcc, min: 30, max: 80, ac: cfg.c },
          { l: "装机 Cap (MW)", v: cap, s: setCap, min: 10, max: 500, ac: C.text },
          { l: "电价 C (元/MWh)", v: price, s: setPrice, min: 300, max: 800, ac: C.text },
        ].map((s, i) => (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
            <div style={{ width: 100, fontSize: 11, color: C.muted }}>{s.l}</div>
            <input type="range" min={s.min} max={s.max} value={s.v} onChange={e => s.s(Number(e.target.value))} style={{ flex: 1, accentColor: s.ac }} />
            <div style={{ width: 60, fontSize: 12, fontWeight: 700, fontFamily: MONO }}>{s.v}</div>
          </div>
        ))}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, margin: "16px 0" }}>
        <Stat label="缺口" value={`${gap.toFixed(1)}%`} sub="及格线 - 实际" color={gap>0?C.devSqBar:C.actual} />
        <Stat label="每日罚款" value={`¥${daily.toFixed(0)}`} sub="考核电量 × 电价" color={C.devSqBar} />
        <Stat label="月度估算" value={`¥${(daily * 30).toLocaleString()}`} sub="按30天计" color={C.devSqBar} />
      </div>

      <div style={{ width: "100%", height: 190 }}>
        <ResponsiveContainer>
          <AreaChart data={curve}>
            <CartesianGrid stroke={C.grid} strokeDasharray="3 3" />
            <XAxis dataKey="x" tick={{fontSize: 8}} label={{ value: "λ %", position: "insideBottomRight", fontSize: 8 }} />
            <YAxis tick={{fontSize: 8}} />
            <ReferenceLine x={acc} stroke={cfg.c} strokeDasharray="3 3" />
            <ReferenceLine x={cfg.tgt} stroke={C.actual} label={{ value: "及格线", position: "top", fontSize: 8 }} />
            <Area type="monotone" dataKey="y" fill={C.devSqBar} stroke={C.devSqBar} fillOpacity={0.1} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <Formula>
        F = (<Tag color={C.actual}>λ及格</Tag> - <Tag color={C.devSqBar}>λ实际</Tag>) × <Tag color="#000">Cap</Tag> × <Tag color={C.accent}>T</Tag> × <Tag color={C.accent}>Ax</Tag> × <Tag color={C.predicted}>C</Tag>
        <div style={{ marginTop: 4, fontSize: 10, color: C.muted }}>
          = ({cfg.tgt}% - {acc}%) × {cap}MW × {cfg.t}h × {cfg.a} × {price}元/MWh = <span style={{ color: C.devSqBar, fontWeight: 700 }}>¥{daily.toFixed(2)}</span>
        </div>
      </Formula>
    </Section>
  );
}

// 区块④：漏报考核 + 免考核情形
function MiscSection() {
  return (
    <Section title="④ 漏报与免考核规则" sub="漏报按小时数累加 · 异常工况申请免考 [cite: 71, 108, 123]">
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, marginBottom: 8 }}>漏报罚则 [cite: 71, 123]</div>
          <div style={{ fontSize: 10.5, color: C.text, spaceY: 4 }}>
            <div style={{ padding: "4px 0", borderBottom: `1px solid ${C.grid}` }}>• 功率预测上报率低于 100%</div>
            <div style={{ padding: "4px 0", borderBottom: `1px solid ${C.grid}` }}>• 每低 1% 考核 <Tag color={C.devSqBar}>Cap × 0.5h</Tag></div>
            <div style={{ padding: "4px 0", borderBottom: `1px solid ${C.grid}` }}>• 单月总考核封顶 <Tag color={C.accent}>5 小时</Tag></div>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, marginBottom: 8 }}>免考核情形 [cite: 108]</div>
          <div style={{ fontSize: 10.5, color: C.muted, spaceY: 4 }}>
            <div style={{ display: "flex", gap: 4 }}><span>⛈</span> <span>自然灾害等不可抗力</span></div>
            <div style={{ display: "flex", gap: 4 }}><span>🛑</span> <span>电网限电时段及后 1 小时</span></div>
            <div style={{ display: "flex", gap: 4 }}><span>📡</span> <span>非电站原因的通道故障</span></div>
            <div style={{ display: "flex", gap: 4 }}><span>🔧</span> <span>经批准的系统计划检修</span></div>
          </div>
        </div>
      </div>
    </Section>
  );
}

// 主 App 容器
export default function SouthernGridApp() {
  return (
    <div style={{ background: C.bg, minHeight: "100vh", padding: "20px 0" }}>
      <div style={{ maxWidth: 720, margin: "0 auto", padding: "0 16px" }}>
        <div style={{ marginBottom: 20 }}>
          <h1 style={{ fontSize: 20, fontWeight: 800, color: C.text, margin: 0, fontFamily: SANS }}>南方区域 · 功率预测考核机制</h1>
          <p style={{ fontSize: 12, color: C.muted, marginTop: 4 }}>《南方区域光伏发电并网运行及辅助服务管理实施细则》解读 </p>
        </div>
        
        <RMSESection />
        <CompTable />
        <PenaltyCalc />
        <MiscSection />

        <div style={{ textAlign: "center", padding: "20px", color: C.muted, fontSize: 10, fontFamily: MONO }}>
          数据及公式来源：附件4《南方区域光伏发电并网运行及辅助服务管理实施细则》
        </div>
      </div>
    </div>
  );
}

// 辅助图表组件
const BarChart = ({ data, children }) => (
  <ResponsiveContainer>
    <ComposedChart data={data} margin={{ top: 5, right: 5, left: -25, bottom: 0 }}>
      <CartesianGrid stroke={C.grid} vertical={false} />
      <XAxis dataKey="hour" hide />
      <YAxis tick={{ fontSize: 8 }} />
      <Tooltip labelStyle={{ display: "none" }} itemStyle={{ fontSize: 10, fontFamily: MONO }} />
      {children}
    </ComposedChart>
  </ResponsiveContainer>
);