// Level over time as an SVG line with a crosshair and tooltip.
const MARGIN = { top: 12, right: 12, bottom: 24, left: 40 };
const MIN_GAP_SECONDS = 5; // a longer pause in readings breaks the line
const SVG = "http://www.w3.org/2000/svg";

function element(name, attributes, text) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

const clock = (time, seconds) =>
  new Date(time * 1000).toLocaleTimeString([], {
    hour: "2-digit", minute: "2-digit", ...(seconds && { second: "2-digit" }),
  });

export function drawLevelChart(container, readings, { minutes, pointSeconds, unit, limit, readable }) {
  if (!readings.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "No readings in this period. Start listening to record some.";
    container.replaceChildren(empty);
    return;
  }
  const { clientWidth: width, clientHeight: height } = container;
  const end = Date.now() / 1000;
  const begin = end - minutes * 60;
  const levels = readings.map((r) => r.level);
  if (limit !== null) levels.push(limit);
  const low = Math.floor((Math.min(...levels) - 2) / 10) * 10;
  const high = Math.ceil((Math.max(...levels) + 2) / 10) * 10;
  const x = (time) =>
    MARGIN.left + ((time - begin) / (end - begin)) * (width - MARGIN.left - MARGIN.right);
  const y = (level) =>
    MARGIN.top + ((high - level) / (high - low)) * (height - MARGIN.top - MARGIN.bottom);

  const svg = element("svg", {
    role: "img",
    "aria-label": `Level over the last ${minutes} minutes in ${unit}. The readings can be downloaded below.`,
  });
  const step = high - low > 50 ? 20 : 10;
  for (let level = low; level <= high; level += step) {
    svg.append(
      element("line", {
        class: "grid", x1: MARGIN.left, x2: width - MARGIN.right, y1: y(level), y2: y(level),
      }),
      element("text", { x: MARGIN.left - 6, y: y(level) + 4, "text-anchor": "end" }, level),
    );
  }
  for (const [time, anchor] of [[begin, "start"], [(begin + end) / 2, "middle"], [end, "end"]]) {
    svg.append(element("text", { x: x(time), y: height - 6, "text-anchor": anchor }, clock(time)));
  }
  if (limit !== null) {
    svg.append(
      element("line", {
        class: "limit", x1: MARGIN.left, x2: width - MARGIN.right, y1: y(limit), y2: y(limit),
      }),
      element("text", { x: MARGIN.left + 4, y: y(limit) - 6 }, `Limit ${limit} ${unit}`),
    );
  }
  const gap = Math.max(MIN_GAP_SECONDS, 2.5 * pointSeconds);
  const runs = []; // readings without a pause between them
  readings.forEach((r, i) => {
    if (i === 0 || r.time - readings[i - 1].time > gap) runs.push([]);
    runs.at(-1).push(r);
  });
  for (const run of runs) {
    const line = run.map((r) => `${x(r.time).toFixed(1)} ${y(r.level).toFixed(1)}`).join("L");
    const [first, last] = [x(run[0].time), x(run.at(-1).time)];
    svg.append(
      element("path", { class: "area", d: `M${line}L${last} ${y(low)}L${first} ${y(low)}Z` }),
      element("path", { class: "line", d: `M${line}` }),
    );
  }

  const crosshair = element("line", {
    class: "crosshair", y1: MARGIN.top, y2: height - MARGIN.bottom, visibility: "hidden",
  });
  const dot = element("circle", { class: "dot", r: 5, visibility: "hidden" });
  svg.append(crosshair, dot);
  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  tooltip.hidden = true;

  const hide = () => {
    crosshair.setAttribute("visibility", "hidden");
    dot.setAttribute("visibility", "hidden");
    tooltip.hidden = true;
  };
  container.onpointermove = (event) => {
    const pointer = event.clientX - container.getBoundingClientRect().left;
    const nearest = readings.reduce((best, r) =>
      Math.abs(x(r.time) - pointer) < Math.abs(x(best.time) - pointer) ? r : best);
    const at = x(nearest.time);
    if (Math.abs(at - pointer) > 24) return hide();
    crosshair.setAttribute("x1", at);
    crosshair.setAttribute("x2", at);
    dot.setAttribute("cx", at);
    dot.setAttribute("cy", y(nearest.level));
    crosshair.setAttribute("visibility", "visible");
    dot.setAttribute("visibility", "visible");
    const sound = nearest.label ? ` · ${readable(nearest.label)}` : "";
    tooltip.textContent =
      `${clock(nearest.time, true)} · ${nearest.level.toFixed(1)} ${unit}${sound}`;
    tooltip.hidden = false;
    const left = at + 10 + tooltip.offsetWidth > width ? at - 10 - tooltip.offsetWidth : at + 10;
    tooltip.style.left = `${Math.max(0, left)}px`;
  };
  container.onpointerleave = hide;
  container.replaceChildren(svg, tooltip);
}
