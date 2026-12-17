// Line icons for the sound classes, on a 24 x 24 grid.
const PATHS = {
  air_conditioner: "M3 5h18v7H3zM6 9h8M7 15c0 2-2 2-2 4M12 15c0 2 0 2 0 4M17 15c0 2 2 2 2 4",
  car_horn: "M3 10v4h4l9 5V5L7 10zM19 9c1.3 1.8 1.3 4.2 0 6M7 14v5h3v-3.3",
  children_playing: "M7 7a2 2 0 1 0 0-4 2 2 0 0 0 0 4M3 10l4 1 4-3M7 11v4l-3 6M7 15l3 6M17 21a4 4 0 1 0 0-8 4 4 0 0 0 0 8M13.5 15.500c2 1.5 5 1.5 7 0",
  dog_bark: "M12 12c-2.5 0-5 3-5 5.500S9 20.5 12 19.500s5 .5 5-2S14.5 12 12 12M5 13a1.5 2 0 1 0 0-4 1.5 2 0 0 0 0 4M9.5 8a1.5 2 0 1 0 0-4 1.5 2 0 0 0 0 4M14.5 8a1.5 2 0 1 0 0-4 1.5 2 0 0 0 0 4M19 13a1.5 2 0 1 0 0-4 1.5 2 0 0 0 0 4",
  drilling: "M3 5h11v6H3zM14 6.500h3v3h-3M17 8h5M5 11l1 8h4l-.5-8M9.7 14H12",
  engine_idling: "M3 16v-4l2-1 2-5h9l3 5 2 1v4zM5 11h14M7 19a2 2 0 0 0 2-2 2 2 0 0 0-4 0 2 2 0 0 0 2 2M17 19a2 2 0 0 0 2-2 2 2 0 0 0-4 0 2 2 0 0 0 2 2",
  gun_shot: "M12 3v5M12 16v5M3 12h5M16 12h5M5.6 5.600l3 3M15.4 15.400l3 3M18.4 5.600l-3 3M8.6 15.400l-3 3",
  jackhammer: "M6 4h12M9 4v9h6V4M10.5 13v3h3v-3M12 16v5M6 21h3M15 21h3M9 8h6",
  siren: "M6 17v-5a6 6 0 0 1 12 0v5M4 17h16v4H4zM12 2v1.500M3.5 5.500l1.2 1.200M20.5 5.500l-1.2 1.200M12 10v3",
  street_music: "M9 18V6l11-2v12M9 18a3 2.5 0 1 1-6 0 3 2.5 0 0 1 6 0M20 16a3 2.5 0 1 1-6 0 3 2.5 0 0 1 6 0M9 10l11-2",
};
const WAVE = "M3 11v2M7 8v8M11 10v4M15 6v12M19 9v6"; // listening, or uncertain

export function soundIcon(label) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", PATHS[label] ?? WAVE);
  svg.append(path);
  return svg;
}
