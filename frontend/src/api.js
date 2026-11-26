import axios from "axios";
export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "/api",
  timeout: 120000,
});
export const authHeaders = (key) =>
  key ? { Authorization: `Bearer ${key}` } : {};
export const errorMessage = (error) =>
  typeof error.response?.data?.detail === "string"
    ? error.response.data.detail
    : "Request failed. Check the server and try again.";
