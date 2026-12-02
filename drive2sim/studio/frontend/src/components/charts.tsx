// Biểu đồ SVG nhỏ, không cần thư viện: đường metric theo bước train (một hoặc nhiều run), chấm so
// sánh hai đại lượng giữa các run (kèm đường Pareto: các run không bị run nào khác vượt cả hai
// mặt), cột nhóm và cột chồng. Màu theo approach hoặc theo chuỗi, cùng một bảng màu.
export interface Point {
  x: number;
  y: number;
  /** Định danh đầy đủ, hiện khi rê chuột. */
  label?: string;
  /** Tên ngắn ghi cạnh chấm, ví dụ approach. */
  name?: string;
  /** Nhóm để chọn màu (ví dụ approach); mặc định là `name`. */
  group?: string;
}

const W = 560;
const H = 240;
const PAD = { left: 62, right: 20, top: 18, bottom: 48 };
// Màu phân loại cho approach: phân biệt được ở cả nền sáng và tối, không trùng màu trạng thái.
const SERIES = ["#5ca8ff", "#c38cff", "#2fc6c6", "#ff8fb1", "#a3c95a", "#f0a35e"];

function ellipsize(text: string, maxChars: number): string {
  return text.length > maxChars ? `${text.slice(0, Math.max(1, maxChars - 1))}…` : text;
}

function niceTicks(min: number, max: number, count = 4): number[] {
  const step = (max - min) / count;
  return Array.from({ length: count + 1 }, (_, i) => min + i * step);
}

function scale(values: number[], margin = 0): [number, number] {
  const min = Math.min(...values);
  const max = Math.max(...values);
  // Đại lượng không âm (thời gian, VRAM, số Gaussian) thì trục không xuống dưới 0.
  const floor = min >= 0 ? 0 : -Infinity;
  if (min === max) return [Math.max(floor, min - 1), max + 1];
  const pad = (max - min) * margin;
  return [Math.max(floor, min - pad), max + pad];
}

function project(points: Point[], margin = 0, height = H) {
  const xRange = scale(points.map((p) => p.x), margin);
  const yRange = scale(points.map((p) => p.y), margin);
  const px = (x: number) => PAD.left + ((x - xRange[0]) / (xRange[1] - xRange[0])) * (W - PAD.left - PAD.right);
  const py = (y: number) => height - PAD.bottom - ((y - yRange[0]) / (yRange[1] - yRange[0])) * (height - PAD.top - PAD.bottom);
  return { xRange, yRange, px, py };
}

function Axes({
  xRange,
  yRange,
  xLabel,
  px,
  py,
  height = H,
}: {
  xRange: [number, number];
  yRange: [number, number];
  xLabel: string;
  px: (x: number) => number;
  py: (y: number) => number;
  height?: number;
}) {
  const yTicks = niceTicks(yRange[0], yRange[1]);
  const xTicks = niceTicks(xRange[0], xRange[1]);
  const digits = (range: [number, number]) => (range[1] - range[0] < 5 ? 2 : range[1] - range[0] < 50 ? 1 : 0);
  // Số lớn (ví dụ số Gaussian) viết gọn để không tràn lề trái.
  const tick = (value: number, range: [number, number]) =>
    Math.abs(range[1]) >= 1e6 ? `${(value / 1e6).toFixed(2)}M` : Math.abs(range[1]) >= 1e4 ? `${Math.round(value / 1e3)}k` : value.toFixed(digits(range));
  return (
    <g>
      {yTicks.map((y) => (
        <g key={`y${y}`}>
          <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={py(y)} y2={py(y)} />
          <text x={PAD.left - 8} y={py(y) + 4} textAnchor="end">
            {tick(y, yRange)}
          </text>
        </g>
      ))}
      {xTicks.map((x, i) => (
        <text key={`x${x}`} x={px(x)} y={height - 26} textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}>
          {tick(x, xRange)}
        </text>
      ))}
      <line className="axis" x1={PAD.left} y1={height - PAD.bottom} x2={W - PAD.right} y2={height - PAD.bottom} />
      {/* Đơn vị trục ngang đặt dưới dãy số trục X để không bao giờ đè chấm hay đường biểu đồ. */}
      <text className="axis-unit" x={W - PAD.right} y={height - 6} textAnchor="end">
        {xLabel}
      </text>
    </g>
  );
}

export function LineChart({ points, label, xLabel }: { points: Point[]; label: string; xLabel: string }) {
  const { xRange, yRange, px, py } = project(points);
  const line = points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ");
  const area = `${px(points[0].x)},${H - PAD.bottom} ${line} ${px(points[points.length - 1].x)},${H - PAD.bottom}`;
  const last = points[points.length - 1];
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      <Axes xRange={xRange} yRange={yRange} xLabel={xLabel} px={px} py={py} />
      <polygon className="area" points={area} />
      <polyline points={line} />
      <circle cx={px(last.x)} cy={py(last.y)} r={3.5} fill="var(--info)" />
    </svg>
  );
}

/** Các điểm không bị điểm nào khác vượt cả hai mặt (y luôn cao là tốt; x theo `xBetter`). */
export function paretoFront(points: Point[], xBetter: "low" | "high"): Point[] {
  const better = (a: number, b: number) => (xBetter === "low" ? a <= b : a >= b);
  return points
    .filter((p) => !points.some((q) => q !== p && better(q.x, p.x) && q.y >= p.y && (q.x !== p.x || q.y !== p.y)))
    .sort((a, b) => a.x - b.x);
}

export function ScatterChart({
  points,
  label,
  xLabel,
  xBetter,
  groups: groupOrder,
  frontByGroup,
}: {
  points: Point[];
  label: string;
  xLabel: string;
  /** Có thì nối các run trên đường Pareto và đánh dấu chúng; không có thì chỉ đánh dấu run tốt nhất. */
  xBetter?: "low" | "high";
  /** Thứ tự nhóm để chọn màu (khớp với chú thích); mặc định theo thứ tự xuất hiện. */
  groups?: string[];
  /** Mỗi nhóm một đường Pareto riêng (ví dụ mỗi split), thay vì một đường chung. */
  frontByGroup?: boolean;
}) {
  const height = 276;
  // Chừa 18% lề để chấm và nhãn nằm gọn trong khung vẽ.
  const { xRange, yRange, px, py } = project(points, 0.18, height);
  const best = Math.max(...points.map((p) => p.y));
  const groups = groupOrder ?? [...new Set(points.map((p) => p.group ?? p.name ?? ""))];
  const groupOf = (p: Point) => p.group ?? p.name ?? "";
  const fronts = !xBetter
    ? []
    : frontByGroup
      ? groups.map((g) => ({ group: g, points: paretoFront(points.filter((p) => groupOf(p) === g), xBetter) }))
      : [{ group: "", points: paretoFront(points, xBetter) }];
  const marked = (p: Point) => (xBetter ? fronts.some((f) => f.points.includes(p)) : p.y === best);
  const dense = points.length > 6;
  const displayName = (p: Point): string => {
    if (!p.name) return "";
    if (!dense || marked(p)) return p.name;
    // Khi nhiều điểm: màu đã thể hiện approach/split (có chú thích dưới biểu đồ), nên điểm không
    // nằm trên biên Pareto chỉ ghi 4 ký tự cuối của run_id để tránh chồng chữ.
    const parts = p.name.trim().split(/\s+/);
    return parts.length > 1 ? parts[parts.length - 1] : p.name;
  };
  // Đặt nhãn 2D theo hộp chữ nhật (trái/phải/trên/dưới) không đè nhau và nằm gọn trong khung vẽ.
  type Box = { x1: number; y1: number; x2: number; y2: number };
  type Placement = { x: number; y: number; anchor: "start" | "end" | "middle"; text: string; leader: boolean };
  const placements = new Map<Point, Placement>();
  const boxes: Box[] = points.map((p) => ({ x1: px(p.x) - 8, y1: py(p.y) - 8, x2: px(p.x) + 8, y2: py(p.y) + 8 }));
  const minX = PAD.left + 4;
  const maxX = W - PAD.right - 4;
  const minY = PAD.top + 12;
  const maxY = height - PAD.bottom - 8;
  const overlaps = (a: Box, b: Box) => a.x1 < b.x2 && a.x2 > b.x1 && a.y1 < b.y2 && a.y2 > b.y1;
  const ordered = [...points].sort((a, b) => (marked(b) ? 1 : 0) - (marked(a) ? 1 : 0) || py(a.y) - py(b.y));
  for (const p of ordered) {
    const text = displayName(p);
    if (!text) continue;
    const cx = px(p.x);
    const cy = py(p.y);
    const w = Math.max(30, text.length * 6.9 + 6);
    const h = 15;
    const rightFirst = cx <= W * 0.68;
    const candidates: { x: number; y: number; anchor: "start" | "end" | "middle" }[] = [
      ...(rightFirst
        ? [
            { x: cx + 11, y: cy + 4, anchor: "start" as const },
            { x: cx - 11, y: cy + 4, anchor: "end" as const },
          ]
        : [
            { x: cx - 11, y: cy + 4, anchor: "end" as const },
            { x: cx + 11, y: cy + 4, anchor: "start" as const },
          ]),
      { x: cx, y: cy - 12, anchor: "middle" },
      { x: cx, y: cy + 20, anchor: "middle" },
      { x: cx + 12, y: cy - 12, anchor: "start" },
      { x: cx - 12, y: cy - 12, anchor: "end" },
      { x: cx + 12, y: cy + 20, anchor: "start" },
      { x: cx - 12, y: cy + 20, anchor: "end" },
      { x: cx, y: cy - 28, anchor: "middle" },
      { x: cx, y: cy + 36, anchor: "middle" },
      { x: cx + 22, y: cy - 24, anchor: "start" },
      { x: cx - 22, y: cy - 24, anchor: "end" },
      { x: cx + 22, y: cy + 32, anchor: "start" },
      { x: cx - 22, y: cy + 32, anchor: "end" },
    ];
    const boxOf = (cand: { x: number; y: number; anchor: "start" | "end" | "middle" }): Box => {
      const x1 = cand.anchor === "start" ? cand.x : cand.anchor === "end" ? cand.x - w : cand.x - w / 2;
      return { x1, y1: cand.y - h + 3, x2: x1 + w, y2: cand.y + 3 };
    };
    const inBounds = (b: Box) => b.x1 >= minX && b.x2 <= maxX && b.y1 >= PAD.top && b.y2 <= height - PAD.bottom;
    let chosen: { x: number; y: number; anchor: "start" | "end" | "middle" } | null = null;
    for (const cand of candidates) {
      const b = boxOf(cand);
      if (inBounds(b) && !boxes.some((q) => overlaps(b, q))) {
        chosen = cand;
        boxes.push(b);
        break;
      }
    }
    // Với điểm Pareto luôn giữ nhãn; điểm không phải Pareto bị kẹt hoàn toàn trong cụm quá dày thì
    // ẩn nhãn tĩnh (rê chuột vẫn hiện đủ thông tin) thay vì đè chữ lên nhau.
    if (!chosen && marked(p)) {
      const fallback = candidates.find((c) => inBounds(boxOf(c))) ?? {
        x: Math.min(maxX - w, Math.max(minX, cx + 10)),
        y: Math.min(maxY, Math.max(minY, cy + 4)),
        anchor: "start" as const,
      };
      chosen = fallback;
      boxes.push(boxOf(fallback));
    }
    if (chosen) {
      const dist = Math.hypot(chosen.x - cx, chosen.y - 4 - cy);
      placements.set(p, { ...chosen, text, leader: dist > 18 });
    }
  }
  const color = (p: Point) => SERIES[Math.max(0, groups.indexOf(groupOf(p))) % SERIES.length];
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label}>
      <Axes xRange={xRange} yRange={yRange} xLabel={xLabel} px={px} py={py} height={height} />
      {fronts.map(
        (front) =>
          front.points.length > 1 && (
            <polyline
              key={front.group}
              className="pareto"
              style={frontByGroup ? { stroke: SERIES[Math.max(0, groups.indexOf(front.group)) % SERIES.length] } : undefined}
              points={front.points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")}
            />
          ),
      )}
      {points.map((p) => {
        const place = placements.get(p);
        const cx = px(p.x);
        const cy = py(p.y);
        return (
          <g key={p.label}>
            {place?.leader && (
              <line className="dot-leader" x1={cx} y1={cy} x2={place.x} y2={place.y - 4} />
            )}
            {marked(p) && <circle cx={cx} cy={cy} r={9.5} fill="none" stroke="var(--accent)" strokeWidth={1.8} />}
            <circle className="dot" cx={cx} cy={cy} r={5.5} fill={color(p)}>
              <title>{`${p.name ? `${p.name} · ` : ""}${p.label}: PSNR ${p.y.toFixed(2)} dB, ${p.x.toFixed(2)} ${xLabel}`}</title>
            </circle>
            {place && (
              <text className="dot-label" x={place.x} y={place.y} textAnchor={place.anchor}>
                {place.text}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

export function seriesColor(index: number): string {
  return SERIES[index % SERIES.length];
}

/** Chú thích màu cho biểu đồ nhiều chuỗi. */
export function Legend({ items }: { items: { name: string; color: string; faded?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((item) => (
        <span key={item.name}>
          <i style={{ background: item.color, opacity: item.faded ? 0.45 : 1 }} />
          {item.name}
        </span>
      ))}
    </div>
  );
}

/** Nhiều đường trên cùng trục, ví dụ PSNR theo bước train của nhiều run. */
export function MultiLineChart({ series, label, xLabel }: { series: { name: string; points: Point[] }[]; label: string; xLabel: string }) {
  const all = series.flatMap((s) => s.points);
  if (!all.length) return null;
  const { xRange, yRange, px, py } = project(all);
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      <Axes xRange={xRange} yRange={yRange} xLabel={xLabel} px={px} py={py} />
      {series.map((s, index) => (
        <polyline key={s.name} points={s.points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")} style={{ stroke: seriesColor(index) }}>
          <title>{s.name}</title>
        </polyline>
      ))}
    </svg>
  );
}

/** Cột nhóm: mỗi nhóm (ví dụ một run) có một cột cho mỗi chuỗi (ví dụ PSNR toàn ảnh, người, xe). */
export function GroupedBarChart({
  groups,
  seriesNames,
  label,
  unit,
}: {
  groups: { label: string; values: (number | null)[] }[];
  seriesNames: string[];
  label: string;
  unit: string;
}) {
  const values = groups.flatMap((g) => g.values).filter((v): v is number => v != null);
  if (!values.length) return null;
  // Trục y không bắt đầu từ 0: PSNR các vùng khác nhau vài dB, bắt đầu từ 0 sẽ làm mất khác biệt.
  const low = Math.floor(Math.min(...values) - 1);
  const high = Math.ceil(Math.max(...values) + 0.5);
  const rotated = groups.length > 5 || groups.some((g) => g.label.length > 14);
  const bottom = rotated ? 86 : PAD.bottom;
  const height = rotated ? 286 : H;
  const py = (y: number) => height - bottom - ((y - low) / (high - low)) * (height - PAD.top - bottom);
  const slot = (W - PAD.left - PAD.right) / groups.length;
  const bar = Math.min(22, (slot * 0.8) / seriesNames.length);
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label}>
      {niceTicks(low, high).map((y) => (
        <g key={y}>
          <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={py(y)} y2={py(y)} />
          <text x={PAD.left - 8} y={py(y) + 4} textAnchor="end">
            {y.toFixed(0)}
          </text>
        </g>
      ))}
      {groups.map((group, gi) => {
        const x0 = PAD.left + gi * slot + (slot - bar * seriesNames.length) / 2;
        const cx = PAD.left + gi * slot + slot / 2;
        const shownLabel = ellipsize(group.label, rotated ? 16 : 14);
        return (
          <g key={group.label}>
            {group.values.map((value, si) =>
              value == null ? null : (
                <rect key={si} className="bar" x={x0 + si * bar} y={py(value)} width={Math.max(2, bar - 2)} height={height - bottom - py(value)} style={{ fill: seriesColor(si) }}>
                  <title>{`${group.label}, ${seriesNames[si]}: ${value.toFixed(2)} ${unit}`}</title>
                </rect>
              ),
            )}
            {rotated ? (
              <text
                className="bar-xlabel"
                x={cx}
                y={height - bottom + 14}
                textAnchor="end"
                transform={`rotate(-38 ${cx} ${height - bottom + 14})`}
              >
                <title>{group.label}</title>
                {shownLabel}
              </text>
            ) : (
              <text x={cx} y={height - 20} textAnchor="middle">
                <title>{group.label}</title>
                {shownLabel}
              </text>
            )}
          </g>
        );
      })}
      <line className="axis" x1={PAD.left} y1={height - bottom} x2={W - PAD.right} y2={height - bottom} />
    </svg>
  );
}

/** Cột chồng nằm ngang: mỗi hàng (một run) chia thành các phần (ví dụ thời gian từng nhóm stage). */
export function StackedBarChart({
  rows,
  partNames,
  label,
  format,
}: {
  rows: { label: string; parts: { value: number; faded?: boolean }[] }[];
  partNames: string[];
  label: string;
  format: (value: number) => string;
}) {
  const totals = rows.map((r) => r.parts.reduce((a, p) => a + p.value, 0));
  const max = Math.max(...totals, 1);
  const rowH = 28;
  const maxLabelLen = Math.max(...rows.map((r) => r.label.length), 8);
  const left = Math.min(188, Math.max(126, Math.round(maxLabelLen * 7.2) + 14));
  const maxChars = Math.max(14, Math.floor((left - 14) / 7.2));
  const height = PAD.top + rows.length * rowH + 10;
  const sx = (v: number) => (v / max) * (W - left - 110);
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label}>
      {rows.map((row, ri) => {
        let x = left;
        const y = PAD.top + ri * rowH;
        return (
          <g key={row.label}>
            <text className="bar-ylabel" x={left - 8} y={y + rowH / 2 + 4} textAnchor="end">
              <title>{row.label}</title>
              {ellipsize(row.label, maxChars)}
            </text>
            {row.parts.map((part, pi) => {
              const w = sx(part.value);
              const rect = (
                <rect key={pi} className="bar" x={x} y={y + 4} width={Math.max(0, w - 1)} height={rowH - 9} style={{ fill: seriesColor(pi), opacity: part.faded ? 0.4 : 1 }}>
                  <title>{`${row.label}, ${partNames[pi]}: ${format(part.value)}${part.faded ? " (cache)" : ""}`}</title>
                </rect>
              );
              x += w;
              return rect;
            })}
            <text className="bar-ylabel" x={x + 6} y={y + rowH / 2 + 4}>
              {format(totals[ri])}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
