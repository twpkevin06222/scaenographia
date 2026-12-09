import { nearestCamera, useCalibration } from "./calibration";
import type { Vec2 } from "./plan";

type Props = {
  /** Plan metres per screen pixel, for strokes and markers that keep their size. */
  px: number;
  view: { x: number; y: number; w: number; h: number };
  toPlan: (e: React.PointerEvent) => Vec2;
};

/** Calibration over the plan: where plan and survey differ, the survey's walls while picking
 * point pairs (or when the fit is unreliable), and the camera path (click it for a frame). */
export function CalibrationLayer({ px, view, toPlan }: Props) {
  const c = useCalibration();
  if (!c.data) return null;
  const { measurements, survey_walls, cameras, fit } = c.data;
  const pts = (at: number[][]) => at.map((q) => q.join(",")).join(" ");
  return (
    <g className="calibration">
      {(c.picking || !fit.reliable) &&
        survey_walls.map((w, i) => {
          const [x1 = 0, y1 = 0, x2 = 0, y2 = 0] = w.flat();
          return <line key={i} className="survey-wall" x1={x1} y1={y1} x2={x2} y2={y2} strokeWidth={3 * px} />;
        })}
      {measurements
        .filter((m) => m.differs || m.id === c.highlight)
        .map((m) => {
          const cls = `difference${m.id === c.highlight ? " selected" : ""}`;
          const width = (m.id === c.highlight ? 6 : 3) * px;
          return m.kind === "ceiling_height" ? (
            <polygon key={m.id} className={cls} points={pts(m.at)} strokeWidth={width} pointerEvents="none" />
          ) : (
            <polyline key={m.id} className={cls} points={pts(m.at)} strokeWidth={width} pointerEvents="none" />
          );
        })}
      {c.showPath && cameras.length > 1 && (
        <>
          <polyline
            className="camera-path"
            points={cameras.map((p) => `${p.x},${p.y}`).join(" ")}
            strokeWidth={2 * px}
            pointerEvents="none"
          />
          <polyline
            className="camera-path-hit"
            points={cameras.map((p) => `${p.x},${p.y}`).join(" ")}
            strokeWidth={14 * px}
            onPointerDown={(e) => {
              e.stopPropagation();
              c.set({ frame: nearestCamera(cameras, toPlan(e)) });
            }}
          >
            <title>Click to see the nearest video frame</title>
          </polyline>
          {c.frame && <circle className="camera-at" cx={c.frame.x} cy={c.frame.y} r={6 * px} />}
        </>
      )}
      {c.pairs.map((p, i) => (
        <g key={i} className="pair">
          <circle cx={p.from[0]} cy={p.from[1]} r={5 * px} />
          {p.to && (
            <>
              <line x1={p.from[0]} y1={p.from[1]} x2={p.to[0]} y2={p.to[1]} strokeWidth={2 * px} />
              <rect x={p.to[0] - 4 * px} y={p.to[1] - 4 * px} width={8 * px} height={8 * px} />
            </>
          )}
          <text x={p.from[0] + 7 * px} y={p.from[1] - 7 * px} fontSize={12 * px}>
            {i + 1}
          </text>
        </g>
      ))}
      {c.picking && (
        <rect
          className="pick-catcher"
          x={view.x}
          y={view.y}
          width={view.w}
          height={view.h}
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            e.stopPropagation();
            c.addPoint(toPlan(e));
          }}
        />
      )}
    </g>
  );
}
