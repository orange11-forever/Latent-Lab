import { useEffect, useRef } from "react";
import * as echarts from "echarts";

interface Props {
  option: echarts.EChartsOption;
  height?: number | string;
}

export function EChart({ option, height = 240 }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!chartRef.current) return;
    chartRef.current.setOption(
      {
        backgroundColor: "transparent",
        textStyle: {
          fontFamily: '"Microsoft YaHei UI", "Segoe UI", sans-serif',
          color: "#8a95a5",
        },
        ...option,
      },
      { notMerge: true, lazyUpdate: true }
    );
  }, [option]);

  return <div ref={containerRef} style={{ width: "100%", height }} />;
}

export const RUN_COLORS = [
  "#36c5a0",
  "#ff6b8b",
  "#b18cff",
  "#4c9aff",
  "#f5c04a",
  "#ff9f43",
];
