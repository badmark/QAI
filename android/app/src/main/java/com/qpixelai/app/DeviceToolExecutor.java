package com.qpixelai.app;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.media.AudioManager;
import android.net.Uri;
import android.os.BatteryManager;
import android.provider.AlarmClock;
import android.provider.Settings;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * On-device tool-calling and Android action engine for QAI.
 * Supports:
 *   1. Structured LLM tool calls: <tool_call>{"name":"...","arguments":{...}}</tool_call>
 *   2. Fast direct intent detection for instant voice / Wear OS device commands.
 */
public class DeviceToolExecutor {
    public static final String NOTES_DIR = "/sdcard/Download/QAI/Notes";

    public static final String SYSTEM_TOOLS_PROMPT =
            "You have on-device Android tools. When the user asks to perform a device action, "
            + "reply with ONLY a tag like <tool_call>{\"name\":\"toggle_flashlight\",\"arguments\":{\"enabled\":true}}</tool_call> "
            + "and a brief confirmation.\n"
            + "Available tools:\n"
            + "- toggle_flashlight(enabled: boolean)\n"
            + "- set_alarm(hour: 0-23, minute: 0-59, label: string)\n"
            + "- set_timer(seconds: int, label: string)\n"
            + "- set_volume(stream: media|ring|alarm, level_percent: 0-100)\n"
            + "- open_app(app_name: string)\n"
            + "- get_device_status()\n"
            + "- get_time()\n"
            + "- open_settings(panel: wifi|bluetooth|display|battery|sound|assistant|main)\n"
            + "- send_sms(to: string, message: string)\n"
            + "- make_call(number: string)\n"
            + "- web_search(query: string)\n"
            + "- create_note(title: string, body: string)\n"
            + "- generate_image(prompt: string)";

    public static class ToolSpec {
        public final String name;
        public final String icon;
        public final String label;
        public final String sampleCommand;

        public ToolSpec(String name, String icon, String label, String sampleCommand) {
            this.name = name;
            this.icon = icon;
            this.label = label;
            this.sampleCommand = sampleCommand;
        }
    }

    public static final ToolSpec[] CATALOG = new ToolSpec[] {
            new ToolSpec("toggle_flashlight", "🔦", "Flashlight", "Turn on flashlight"),
            new ToolSpec("set_timer",         "⏱", "Timer",      "Set a 5 minute timer"),
            new ToolSpec("set_alarm",         "⏰", "Alarm",      "Set alarm for 7:30"),
            new ToolSpec("set_volume",        "🔊", "Volume",     "Set volume to 50%"),
            new ToolSpec("open_app",          "📱", "Open App",   "Open Camera"),
            new ToolSpec("get_device_status", "🔋", "Status",     "Battery and RAM status"),
            new ToolSpec("get_time",          "🕒", "Time/Date",  "What time is it?"),
            new ToolSpec("open_settings",     "⚙", "Settings",   "Open WiFi settings"),
            new ToolSpec("send_sms",          "💬", "Send SMS",   "Text Mom hello"),
            new ToolSpec("make_call",         "📞", "Call",       "Call 555-1234"),
            new ToolSpec("web_search",        "🌐", "Web Search", "Search weather today"),
            new ToolSpec("create_note",       "📝", "Save Note",  "Note buy groceries"),
            new ToolSpec("generate_image",    "🎨", "Imagine",    "/imagine neon mountains")
    };

    public static class ToolResult {
        public final boolean matched;
        public final boolean ok;
        public final String toolName;
        public final String summary;
        public final String imagePrompt; /* non-null when generate_image tool invoked */

        public ToolResult(boolean matched, boolean ok, String toolName, String summary, String imagePrompt) {
            this.matched = matched;
            this.ok = ok;
            this.toolName = toolName;
            this.summary = summary;
            this.imagePrompt = imagePrompt;
        }

        public static ToolResult none() {
            return new ToolResult(false, false, "", "", null);
        }
    }

    private static final Pattern TOOL_CALL_PATTERN = Pattern.compile(
            "<tool_call>\\s*(\\{.*?\\})\\s*</tool_call>", Pattern.DOTALL);

    private static final List<String> recentLogs = new ArrayList<>();

    public static List<String> getRecentLogs() {
        synchronized (recentLogs) {
            return new ArrayList<>(recentLogs);
        }
    }

    private static void logExecution(String tool, String summary) {
        String ts = new SimpleDateFormat("HH:mm:ss", Locale.US).format(new Date());
        synchronized (recentLogs) {
            recentLogs.add(0, ts + " · " + tool + " → " + summary);
            if (recentLogs.size() > 30) recentLogs.remove(recentLogs.size() - 1);
        }
    }

    /** Parse and execute <tool_call>{...}</tool_call> emitted by Qwen4-35B-A3B. */
    public static ToolResult tryExecuteModelToolCall(Context ctx, String modelOutput) {
        if (modelOutput == null || !modelOutput.contains("<tool_call>")) return ToolResult.none();
        Matcher m = TOOL_CALL_PATTERN.matcher(modelOutput);
        if (!m.find()) return ToolResult.none();
        try {
            JSONObject obj = new JSONObject(m.group(1));
            String name = obj.optString("name", "").trim();
            JSONObject args = obj.optJSONObject("arguments");
            if (args == null) args = new JSONObject();
            return executeTool(ctx, name, args);
        } catch (Exception e) {
            return new ToolResult(true, false, "parse_error", "Invalid tool_call JSON: " + e.getMessage(), null);
        }
    }

    /** Fast local parser for direct voice/watch/quick-action commands. */
    public static ToolResult tryDirectCommand(Context ctx, String input) {
        if (input == null) return ToolResult.none();
        String raw = input.trim();
        String lower = raw.toLowerCase(Locale.US);

        try {
            /* Flashlight */
            if (lower.matches(".*(turn on|enable|switch on).*(flashlight|torch).*")
                    || lower.equals("flashlight on")) {
                JSONObject a = new JSONObject(); a.put("enabled", true);
                return executeTool(ctx, "toggle_flashlight", a);
            }
            if (lower.matches(".*(turn off|disable|switch off).*(flashlight|torch).*")
                    || lower.equals("flashlight off")) {
                JSONObject a = new JSONObject(); a.put("enabled", false);
                return executeTool(ctx, "toggle_flashlight", a);
            }

            /* Device status (battery / RAM) */
            if (lower.matches(".*(battery|ram status|device status|system status|how much battery|how much ram).*")) {
                return executeTool(ctx, "get_device_status", new JSONObject());
            }

            /* Time / date */
            if (lower.matches("^(what time is it|what is the time|time|date|what is today'?s date)\\??$")) {
                return executeTool(ctx, "get_time", new JSONObject());
            }

            /* Timer: "set a 5 minute timer" / "timer 30 seconds" */
            Matcher tm = Pattern.compile("(?:set (?:a )?)?timer(?: for)? (\\d+)\\s*(sec|second|seconds|min|minute|minutes|hr|hour|hours)?",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            Matcher tmAlt = Pattern.compile("set (?:a )?(\\d+)\\s*(sec|second|seconds|min|minute|minutes|hr|hour|hours)\\s+timer",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            Matcher useTm = tm.find() ? tm : (tmAlt.find() ? tmAlt : null);
            if (useTm != null) {
                int val = Integer.parseInt(useTm.group(1));
                String unit = useTm.group(2) != null ? useTm.group(2).toLowerCase(Locale.US) : "minutes";
                int secs = unit.startsWith("h") ? val * 3600 : (unit.startsWith("s") ? val : val * 60);
                JSONObject a = new JSONObject();
                a.put("seconds", secs);
                a.put("label", "QAI Timer");
                return executeTool(ctx, "set_timer", a);
            }

            /* Alarm: "set alarm for 7:30" */
            Matcher am = Pattern.compile("set (?:an )?alarm (?:for |at )?(\\d{1,2})(?::(\\d{2}))?\\s*(am|pm)?",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            if (am.find()) {
                int hr = Integer.parseInt(am.group(1));
                int min = am.group(2) != null ? Integer.parseInt(am.group(2)) : 0;
                String ampm = am.group(3) != null ? am.group(3).toLowerCase(Locale.US) : "";
                if (ampm.equals("pm") && hr < 12) hr += 12;
                if (ampm.equals("am") && hr == 12) hr = 0;
                JSONObject a = new JSONObject();
                a.put("hour", hr);
                a.put("minute", min);
                a.put("label", "QAI Alarm");
                return executeTool(ctx, "set_alarm", a);
            }

            /* Volume: "set volume to 50%" */
            Matcher vm = Pattern.compile("set (media |ring |alarm )?volume(?: to)? (\\d{1,3})%?",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            if (vm.find()) {
                String stream = vm.group(1) != null ? vm.group(1).trim().toLowerCase(Locale.US) : "media";
                int pct = Math.max(0, Math.min(100, Integer.parseInt(vm.group(2))));
                JSONObject a = new JSONObject();
                a.put("stream", stream);
                a.put("level_percent", pct);
                return executeTool(ctx, "set_volume", a);
            }

            /* Open Settings panels */
            if (lower.startsWith("open ") && lower.contains("settings")) {
                String panel = "main";
                if (lower.contains("wifi") || lower.contains("wi-fi")) panel = "wifi";
                else if (lower.contains("bluetooth")) panel = "bluetooth";
                else if (lower.contains("display") || lower.contains("brightness")) panel = "display";
                else if (lower.contains("battery")) panel = "battery";
                else if (lower.contains("sound") || lower.contains("volume")) panel = "sound";
                else if (lower.contains("assistant")) panel = "assistant";
                JSONObject a = new JSONObject(); a.put("panel", panel);
                return executeTool(ctx, "open_settings", a);
            }

            /* Open App: "open camera", "launch spotify" */
            Matcher om = Pattern.compile("^(?:open|launch|start)\\s+([A-Za-z0-9 ._+-]{2,32})$",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            if (om.find() && !lower.contains("api") && !lower.contains("menu")) {
                JSONObject a = new JSONObject();
                a.put("app_name", om.group(1).trim());
                return executeTool(ctx, "open_app", a);
            }

            /* Create note: "note buy milk" / "save note ..." */
            Matcher nm = Pattern.compile("^(?:take a note|create note|save note|note)[:\\s]+(.+)$",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            if (nm.find()) {
                JSONObject a = new JSONObject();
                a.put("title", "Quick Note");
                a.put("body", nm.group(1).trim());
                return executeTool(ctx, "create_note", a);
            }

            /* Web search */
            Matcher wm = Pattern.compile("^(?:search|google|look up)(?: for)?\\s+(.+)$",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            if (wm.find()) {
                JSONObject a = new JSONObject();
                a.put("query", wm.group(1).trim());
                return executeTool(ctx, "web_search", a);
            }

            /* Make call */
            Matcher cm = Pattern.compile("^(?:call|dial)\\s+([+0-9()\\- ]{3,20})$",
                    Pattern.CASE_INSENSITIVE).matcher(raw);
            if (cm.find()) {
                JSONObject a = new JSONObject();
                a.put("number", cm.group(1).trim());
                return executeTool(ctx, "make_call", a);
            }
        } catch (Exception ignored) {
        }
        return ToolResult.none();
    }

    public static ToolResult executeTool(Context ctx, String name, JSONObject args) {
        try {
            switch (name) {
                case "toggle_flashlight": {
                    boolean on = args.optBoolean("enabled", true);
                    CameraManager cam = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
                    String torchId = null;
                    for (String id : cam.getCameraIdList()) {
                        Boolean hasFlash = cam.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
                        if (Boolean.TRUE.equals(hasFlash)) { torchId = id; break; }
                    }
                    if (torchId == null) return finish(false, name, "No flashlight available on this device.");
                    cam.setTorchMode(torchId, on);
                    return finish(true, name, on ? "Flashlight turned ON." : "Flashlight turned OFF.");
                }

                case "set_timer": {
                    int secs = Math.max(1, args.optInt("seconds", 60));
                    String label = args.optString("label", "QAI Timer");
                    Intent i = new Intent(AlarmClock.ACTION_SET_TIMER)
                            .putExtra(AlarmClock.EXTRA_LENGTH, secs)
                            .putExtra(AlarmClock.EXTRA_MESSAGE, label)
                            .putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(i);
                    String human = secs >= 60 ? ((secs / 60) + " min" + (secs % 60 > 0 ? " " + (secs % 60) + "s" : "")) : (secs + "s");
                    return finish(true, name, "Timer set for " + human + ".");
                }

                case "set_alarm": {
                    int hr = Math.max(0, Math.min(23, args.optInt("hour", 7)));
                    int min = Math.max(0, Math.min(59, args.optInt("minute", 0)));
                    String label = args.optString("label", "QAI Alarm");
                    Intent i = new Intent(AlarmClock.ACTION_SET_ALARM)
                            .putExtra(AlarmClock.EXTRA_HOUR, hr)
                            .putExtra(AlarmClock.EXTRA_MINUTES, min)
                            .putExtra(AlarmClock.EXTRA_MESSAGE, label)
                            .putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(i);
                    return finish(true, name, String.format(Locale.US, "Alarm set for %02d:%02d (%s).", hr, min, label));
                }

                case "set_volume": {
                    String streamName = args.optString("stream", "media").toLowerCase(Locale.US);
                    int pct = Math.max(0, Math.min(100, args.optInt("level_percent", 50)));
                    int stream = streamName.contains("ring") ? AudioManager.STREAM_RING
                            : streamName.contains("alarm") ? AudioManager.STREAM_ALARM
                            : AudioManager.STREAM_MUSIC;
                    AudioManager am = (AudioManager) ctx.getSystemService(Context.AUDIO_SERVICE);
                    int max = am.getStreamMaxVolume(stream);
                    int target = Math.round((pct / 100f) * max);
                    am.setStreamVolume(stream, target, 0);
                    return finish(true, name, "Set " + streamName + " volume to " + pct + "%.");
                }

                case "open_app": {
                    String query = args.optString("app_name", "").trim().toLowerCase(Locale.US);
                    if (query.isEmpty()) return finish(false, name, "No app name specified.");
                    PackageManager pm = ctx.getPackageManager();
                    List<ApplicationInfo> apps = pm.getInstalledApplications(0);
                    Intent launch = null;
                    String matchedName = null;
                    for (ApplicationInfo ai : apps) {
                        CharSequence lbl = pm.getApplicationLabel(ai);
                        if (lbl == null) continue;
                        String l = lbl.toString().toLowerCase(Locale.US);
                        if (l.equals(query) || l.contains(query)) {
                            Intent cand = pm.getLaunchIntentForPackage(ai.packageName);
                            if (cand != null) {
                                launch = cand;
                                matchedName = lbl.toString();
                                if (l.equals(query)) break;
                            }
                        }
                    }
                    if (launch == null) return finish(false, name, "Could not find installed app: " + query);
                    launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(launch);
                    return finish(true, name, "Opened " + matchedName + ".");
                }

                case "get_device_status": {
                    Intent bat = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
                    int pct = -1;
                    boolean charging = false;
                    if (bat != null) {
                        int lvl = bat.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
                        int scale = bat.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
                        if (lvl >= 0 && scale > 0) pct = Math.round(100f * lvl / scale);
                        int st = bat.getIntExtra(BatteryManager.EXTRA_STATUS, -1);
                        charging = (st == BatteryManager.BATTERY_STATUS_CHARGING || st == BatteryManager.BATTERY_STATUS_FULL);
                    }
                    double availGb = Qwen4Runtime.readAvailableRamGb();
                    double totalGb = Qwen4Runtime.readDeviceRamGb();
                    String ip = OpenAiServer.getLocalIpAddress();
                    String msg = String.format(Locale.US,
                            "Battery: %d%%%s · RAM: %.1f/%.1f GB free · IP: %s",
                            pct, charging ? " (charging)" : "", availGb, totalGb, ip);
                    return finish(true, name, msg);
                }

                case "get_time": {
                    String now = new SimpleDateFormat("EEEE, MMM d, yyyy · h:mm a", Locale.US).format(new Date());
                    return finish(true, name, now);
                }

                case "open_settings": {
                    String panel = args.optString("panel", "main").toLowerCase(Locale.US);
                    String action = Settings.ACTION_SETTINGS;
                    if (panel.contains("wifi")) action = Settings.ACTION_WIFI_SETTINGS;
                    else if (panel.contains("bluetooth")) action = Settings.ACTION_BLUETOOTH_SETTINGS;
                    else if (panel.contains("display")) action = Settings.ACTION_DISPLAY_SETTINGS;
                    else if (panel.contains("battery")) action = Settings.ACTION_BATTERY_SAVER_SETTINGS;
                    else if (panel.contains("sound")) action = Settings.ACTION_SOUND_SETTINGS;
                    else if (panel.contains("assistant")) action = Settings.ACTION_VOICE_INPUT_SETTINGS;
                    ctx.startActivity(new Intent(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return finish(true, name, "Opened " + panel + " settings.");
                }

                case "send_sms": {
                    String to = args.optString("to", "");
                    String body = args.optString("message", "");
                    Intent i = new Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:" + Uri.encode(to)))
                            .putExtra("sms_body", body)
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(i);
                    return finish(true, name, "Prepared SMS to " + to + ".");
                }

                case "make_call": {
                    String num = args.optString("number", "");
                    Intent i = new Intent(Intent.ACTION_DIAL, Uri.parse("tel:" + Uri.encode(num)))
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(i);
                    return finish(true, name, "Opened dialer for " + num + ".");
                }

                case "web_search": {
                    String q = args.optString("query", "");
                    Intent i = new Intent(Intent.ACTION_VIEW,
                            Uri.parse("https://www.google.com/search?q=" + Uri.encode(q)))
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(i);
                    return finish(true, name, "Searching the web for \"" + q + "\".");
                }

                case "create_note": {
                    String title = args.optString("title", "Note");
                    String body = args.optString("body", "");
                    File dir = new File(NOTES_DIR);
                    if (!dir.exists()) dir.mkdirs();
                    String slug = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
                    File noteFile = new File(dir, "note_" + slug + ".md");
                    String content = "# " + title + "\n\n" + body + "\n";
                    try (FileOutputStream fos = new FileOutputStream(noteFile)) {
                        fos.write(content.getBytes(StandardCharsets.UTF_8));
                    }
                    return finish(true, name, "Saved note to " + noteFile.getName() + ".");
                }

                case "generate_image": {
                    String p = args.optString("prompt", "").trim();
                    if (p.isEmpty()) return finish(false, name, "Image prompt is empty.");
                    logExecution(name, "Generating: " + p);
                    return new ToolResult(true, true, name, "Generating image: " + p, p);
                }

                default:
                    return finish(false, name, "Unknown tool: " + name);
            }
        } catch (Exception e) {
            return finish(false, name, "Tool error: " + e.getMessage());
        }
    }

    private static ToolResult finish(boolean ok, String name, String summary) {
        logExecution(name, summary);
        return new ToolResult(true, ok, name, summary, null);
    }
}
