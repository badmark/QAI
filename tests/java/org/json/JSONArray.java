package org.json;

import java.util.ArrayList;
import java.util.List;

/** Minimal pure-JVM JSONArray shim for running OpenAiServer E2E tests outside Android ART. */
public class JSONArray {
    private final List<Object> list = new ArrayList<>();

    public JSONArray put(Object val) { list.add(val); return this; }
    public int length() { return list.size(); }
    public JSONObject getJSONObject(int i) { return (JSONObject) list.get(i); }
    public String getString(int i) { return String.valueOf(list.get(i)); }
    public int getInt(int i) { return ((Number) list.get(i)).intValue(); }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < list.size(); i++) {
            if (i > 0) sb.append(',');
            Object v = list.get(i);
            if (v == null || v == JSONObject.NULL) sb.append("null");
            else if (v instanceof Number || v instanceof Boolean || v instanceof JSONObject || v instanceof JSONArray) sb.append(v.toString());
            else sb.append(JSONObject.quote(v.toString()));
        }
        return sb.append(']').toString();
    }
}
