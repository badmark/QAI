package org.json;

import java.util.LinkedHashMap;
import java.util.Map;

/** Minimal pure-JVM JSONObject shim for running OpenAiServer E2E tests outside Android ART. */
public class JSONObject {
    public static final Object NULL = new Object() {
        @Override public String toString() { return "null"; }
    };

    private final Map<String, Object> map = new LinkedHashMap<>();

    public JSONObject() {}
    public JSONObject(String src) {
        if (src == null || !src.trim().startsWith("{")) throw new RuntimeException("Invalid JSON");
    }

    public JSONObject put(String key, Object val) { map.put(key, val); return this; }
    public JSONObject put(String key, int val)    { map.put(key, val); return this; }
    public JSONObject put(String key, long val)   { map.put(key, val); return this; }
    public JSONObject put(String key, double val) { map.put(key, val); return this; }
    public JSONObject put(String key, boolean val){ map.put(key, val); return this; }
    public Object opt(String k)                   { return map.get(k); }
    public String optString(String k, String def) { Object v = map.get(k); return v != null ? v.toString() : def; }
    public int optInt(String k, int def)          { Object v = map.get(k); return v instanceof Number ? ((Number) v).intValue() : def; }
    public boolean optBoolean(String k, boolean d){ Object v = map.get(k); return v instanceof Boolean ? (Boolean) v : d; }
    public JSONObject optJSONObject(String k)     { Object v = map.get(k); return v instanceof JSONObject ? (JSONObject) v : null; }
    public JSONArray optJSONArray(String k)       { Object v = map.get(k); return v instanceof JSONArray ? (JSONArray) v : null; }
    public JSONArray getJSONArray(String k)       { JSONArray a = optJSONArray(k); if (a == null) throw new RuntimeException("Missing " + k); return a; }

    public static String quote(String s) {
        if (s == null) return "\"\"";
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "\\r") + "\"";
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("{");
        boolean first = true;
        for (Map.Entry<String, Object> e : map.entrySet()) {
            if (!first) sb.append(',');
            first = false;
            sb.append(quote(e.getKey())).append(':');
            Object v = e.getValue();
            if (v == null || v == NULL) sb.append("null");
            else if (v instanceof Number || v instanceof Boolean || v instanceof JSONObject || v instanceof JSONArray) sb.append(v.toString());
            else sb.append(quote(v.toString()));
        }
        return sb.append('}').toString();
    }
}
