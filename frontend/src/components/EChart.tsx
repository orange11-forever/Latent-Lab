import { useEffect, useRef } from "react";
import type { EChartsOption } from "echarts";
import { init, use, type ECharts } from "echarts/core";
import { BarChart, HeatmapChart, LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, LegendComponent, MarkAreaComponent, MarkPointComponent, TooltipComponent, VisualMapComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";

use([BarChart, HeatmapChart, LineChart, ScatterChart, GridComponent, LegendComponent,
  MarkAreaComponent, MarkPointComponent, TooltipComponent, VisualMapComponent, CanvasRenderer]);

interface Props {
  option: EChartsOption;
  height?: number | string;
  onCellClick?: (params: any) => void;
}

export function EChart({ option, height = 240, onCellClick }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<ECharts | null>(null);
  const clickRef = useRef(onCellClick);
  clickRef.current = onCellClick;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = init(el, undefined, { renderer: "canvas" });
    chart.on("click", event => clickRef.current?.(event));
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
