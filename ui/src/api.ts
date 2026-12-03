// Cliente de la API de inferencia. Todas las llamadas van a /api (nginx o el proxy de Vite
// lo reenvían a la API real), así no hay problemas de CORS y las credenciales no van en el bundle.
export type Info = {
  team: string; station: string; version: string; mode: "a" | "b" | "c";
  model: string; model_version: string; data_version: string; predictor: string; timestamp: string;
};
export type Detection = { bbox: [number, number, number, number]; score: number; label?: string };
export type Prediction = {
  verdict: "OK" | "DEFECTO"; confidence: number; mode: "a" | "b" | "c";
  detections?: Detection[]; image_size: [number, number]; inference_ms: number;
};
export type Creds = { user: string; pass: string };

// Franja de revisión manual (misma que review_band del model_card por defecto).
export const REVIEW_BAND: [number, number] = [0.4, 0.6];

const header = (c: Creds) => ({ Authorization: "Basic " + btoa(unescape(encodeURIComponent(`${c.user}:${c.pass}`))) });

async function request<T>(path: string, c: Creds, init: RequestInit = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { ...init, headers: { ...header(c), ...(init.headers || {}) } });
  } catch {
    throw new Error("No se pudo conectar con la API. ¿Está levantado el servicio?");
  }
  if (res.status === 401) throw new Error("Usuario o contraseña incorrectos.");
  if (res.status === 400) throw new Error("El archivo no es una imagen válida.");
  if (!res.ok) throw new Error(`Error del servicio (HTTP ${res.status}).`);
  return res.json();
}

export const getInfo = (c: Creds) => request<Info>("/info", c);

export function predict(c: Creds, file: File) {
  const body = new FormData();
  body.append("file", file);
  return request<Prediction>("/predict", c, { method: "POST", body });
}
