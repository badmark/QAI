import com.qpixelai.app.ChatExporter;
import com.qpixelai.app.ImageGenRuntime;
import com.qpixelai.app.OpenAiServer;
import com.qpixelai.app.Qwen4Runtime;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Automated Java E2E test suite for QAI-P11 & QAI-S25:
 *   1. ImageGenRuntime model selection (SDXS-512 vs SD-Turbo regression)
 *   2. ImageGenRuntime sd-cli argument generation (1-step euler vs 4-step euler_a)
 *   3. ImageGenRuntime live HTTP redirect download & cancellation
 *   4. OpenAiServer live HTTP endpoints (open mode + Bearer API key mode + CORS + 404 escaping)
 *   5. Qwen4Runtime LMKD-safe RAM sizing
 */
public class QaiE2eTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError("FAIL: " + msg);
    }

    private static void testImageModelSelection() throws Exception {
        System.out.print("[E2E] ImageGenRuntime SDXS-512 vs SD-Turbo selection... ");
        ImageGenRuntime rt = new ImageGenRuntime();
        check(ImageGenRuntime.MODEL_KEY_SDXS.equals(rt.getSelectedModelKey()), "default must be sdxs");

        check(ImageGenRuntime.filenameForKey(ImageGenRuntime.MODEL_KEY_SDXS).equals(ImageGenRuntime.SDXS_FILENAME),
                "sdxs key must map to SDXS filename");
        check(ImageGenRuntime.urlForKey(ImageGenRuntime.MODEL_KEY_SDXS).equals(ImageGenRuntime.SDXS_URL),
                "sdxs key must map to SDXS URL (never SD-Turbo)");
        check(ImageGenRuntime.filenameForKey(ImageGenRuntime.MODEL_KEY_SDTURBO).equals(ImageGenRuntime.SDTURBO_FILENAME),
                "sdturbo key must map to SD-Turbo filename");
        check(ImageGenRuntime.urlForKey(ImageGenRuntime.MODEL_KEY_SDTURBO).equals(ImageGenRuntime.SDTURBO_URL),
                "sdturbo key must map to SD-Turbo URL");

        /* Create temp dir with BOTH mock >50MB files */
        File tmpDir = Files.createTempDirectory("qai_e2e_models").toFile();
        File fSdxs = new File(tmpDir, ImageGenRuntime.SDXS_FILENAME);
        File fTurbo = new File(tmpDir, ImageGenRuntime.SDTURBO_FILENAME);
        byte[] chunk = new byte[1024 * 1024];
        try (FileOutputStream o1 = new FileOutputStream(fSdxs);
             FileOutputStream o2 = new FileOutputStream(fTurbo)) {
            for (int i = 0; i < 52; i++) {
                o1.write(chunk);
                o2.write(chunk);
            }
        }

        String[] dirs = new String[] { tmpDir.getAbsolutePath() };
        File pickedSdxs = ImageGenRuntime.findInstalledModelInDirs(ImageGenRuntime.MODEL_KEY_SDXS, dirs);
        check(pickedSdxs != null && pickedSdxs.getName().equals(ImageGenRuntime.SDXS_FILENAME),
                "when sdxs is selected, MUST pick SDXS-512 even if SD-Turbo is also present");

        File pickedTurbo = ImageGenRuntime.findInstalledModelInDirs(ImageGenRuntime.MODEL_KEY_SDTURBO, dirs);
        check(pickedTurbo != null && pickedTurbo.getName().equals(ImageGenRuntime.SDTURBO_FILENAME),
                "when sdturbo is selected, MUST pick SD-Turbo");

        List<String> argsSdxs = ImageGenRuntime.buildSdCliArgs("/bin/sd", fSdxs, "cat", 512, 512, 0, 6, "/tmp/out.png");
        check(argsSdxs.contains("1") && argsSdxs.contains("euler") && argsSdxs.contains("--vae-tiling"),
                "SDXS-512 must use 1 step, euler sampler, and --vae-tiling");

        List<String> argsTurbo = ImageGenRuntime.buildSdCliArgs("/bin/sd", fTurbo, "cat", 512, 512, 0, 6, "/tmp/out.png");
        check(argsTurbo.contains("4") && argsTurbo.contains("euler_a") && argsTurbo.contains("--vae-tiling"),
                "SD-Turbo must use 4 steps, euler_a sampler, and --vae-tiling");

        fSdxs.delete();
        fTurbo.delete();
        tmpDir.delete();
        System.out.println("PASS");
    }

    private static void testHttpDownloadAndRedirect() throws Exception {
        System.out.print("[E2E] ImageGenRuntime HTTP 302 redirect download & cancel... ");
        byte[] payload = "QAI_MOCK_GGUF_PAYLOAD_DATA_1234567890".getBytes(StandardCharsets.UTF_8);

        ServerSocket ss = new ServerSocket(0);
        int port = ss.getLocalPort();
        Thread srv = new Thread(() -> {
            for (int r = 0; r < 4; r++) {
                try (Socket s = ss.accept()) {
                    InputStream in = s.getInputStream();
                    byte[] buf = new byte[2048];
                    int n = in.read(buf);
                    String req = (n > 0) ? new String(buf, 0, n, StandardCharsets.UTF_8) : "";
                    OutputStream out = s.getOutputStream();
                    if (req.startsWith("GET /redirect")) {
                        String resp = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:" + port + "/file.gguf\r\nContent-Length: 0\r\n\r\n";
                        out.write(resp.getBytes(StandardCharsets.UTF_8));
                    } else {
                        String resp = "HTTP/1.1 200 OK\r\nContent-Length: " + payload.length + "\r\n\r\n";
                        out.write(resp.getBytes(StandardCharsets.UTF_8));
                        out.write(payload);
                    }
                    out.flush();
                } catch (Exception ignored) {
                    break;
                }
            }
        });
        srv.setDaemon(true);
        srv.start();

        File tmpDir = Files.createTempDirectory("qai_e2e_dl").toFile();
        final File[] done = new File[1];
        final String[] err = new String[1];
        AtomicBoolean cancel = new AtomicBoolean(false);

        ImageGenRuntime.downloadModel("http://127.0.0.1:" + port + "/redirect", "test_sdxs.gguf",
                tmpDir.getAbsolutePath(), cancel, new ImageGenRuntime.DownloadListener() {
                    @Override public void onProgress(long dl, long tot) {}
                    @Override public void onComplete(File f) { done[0] = f; }
                    @Override public void onError(String m) { err[0] = m; }
                });

        check(err[0] == null && done[0] != null && done[0].isFile() && done[0].length() == payload.length,
                "redirect download must succeed with exact byte length (err=" + err[0] + ")");

        /* Test pre-cancelled download cleans up .part and reports error */
        cancel.set(true);
        done[0] = null;
        err[0] = null;
        ImageGenRuntime.downloadModel("http://127.0.0.1:" + port + "/file.gguf", "cancelled.gguf",
                tmpDir.getAbsolutePath(), cancel, new ImageGenRuntime.DownloadListener() {
                    @Override public void onProgress(long dl, long tot) {}
                    @Override public void onComplete(File f) { done[0] = f; }
                    @Override public void onError(String m) { err[0] = m; }
                });
        check(done[0] == null && err[0] != null && err[0].contains("cancelled"),
                "cancelled download must abort cleanly");
        check(!new File(tmpDir, "cancelled.gguf.part").exists(), ".part file must be removed on cancel");

        ss.close();
        new File(tmpDir, "test_sdxs.gguf").delete();
        tmpDir.delete();
        System.out.println("PASS");
    }

    private static int httpStatus(String urlStr, String method, String bearer) throws Exception {
        HttpURLConnection c = (HttpURLConnection) new URL(urlStr).openConnection();
        c.setRequestMethod(method);
        if (bearer != null) c.setRequestProperty("Authorization", "Bearer " + bearer);
        int code = c.getResponseCode();
        c.disconnect();
        return code;
    }

    private static String httpBody(String urlStr, String bearer) throws Exception {
        HttpURLConnection c = (HttpURLConnection) new URL(urlStr).openConnection();
        if (bearer != null) c.setRequestProperty("Authorization", "Bearer " + bearer);
        InputStream in = (c.getResponseCode() < 400) ? c.getInputStream() : c.getErrorStream();
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[4096];
        int n;
        while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
        c.disconnect();
        return new String(bos.toByteArray(), StandardCharsets.UTF_8);
    }

    private static void testOpenAiServer() throws Exception {
        System.out.print("[E2E] OpenAiServer (open mode + Bearer API key + CORS + 404 JSON)... ");
        Qwen4Runtime qrt = new Qwen4Runtime();
        ImageGenRuntime irt = new ImageGenRuntime();
        OpenAiServer srv = new OpenAiServer(null, qrt, irt, "E2E-Test-Device");

        /* 1. Open mode (no API key) */
        int port;
        try (ServerSocket probe = new ServerSocket(0)) { port = probe.getLocalPort(); }
        srv.start(port, "");
        String base = "http://127.0.0.1:" + port;

        check(httpStatus(base + "/health", "GET", null) == 200, "/health must return 200");
        String healthBody = httpBody(base + "/health", null);
        check(healthBody.contains("\"auth_required\":false"), "auth_required must be false in open mode");
        check(healthBody.contains("\"wear_bridge\":true"), "/health must advertise wear_bridge:true");
        check(httpStatus(base + "/v1/wear/status", "GET", null) == 200, "/v1/wear/status must return 200");
        check(httpBody(base + "/v1/wear/status", null).contains("\"tools_enabled\":true"), "/v1/wear/status must advertise tools");
        check(httpStatus(base + "/v1/models", "GET", null) == 200, "/v1/models must return 200 without key");
        String modelsBody = httpBody(base + "/v1/models", null);
        check(modelsBody.contains("qwen4-35b-a3b"), "/v1/models must list qwen4-35b-a3b");
        check(httpStatus(base + "/v1/chat/completions", "OPTIONS", null) == 204, "CORS OPTIONS must return 204");
        check(httpStatus(base + "/does-not-exist", "GET", null) == 404, "unknown path must return 404");

        /* 2. Protected mode (with API key) */
        srv.start(port, "test-secret-123");
        check(httpStatus(base + "/health", "GET", null) == 200, "/health stays open");
        check(httpBody(base + "/health", null).contains("\"auth_required\":true"), "auth_required must be true");
        check(httpStatus(base + "/v1/models", "GET", null) == 401, "missing key must return 401");
        check(httpStatus(base + "/v1/models", "GET", "wrong-key") == 401, "wrong key must return 401");
        check(httpStatus(base + "/v1/models", "GET", "test-secret-123") == 200, "valid Bearer key must return 200");

        srv.stop();
        System.out.println("PASS");
    }

    private static void testRamBudgetSizing() {
        System.out.print("[E2E] Qwen4Runtime LMKD-safe RAM sizing... ");
        int hotP11 = Qwen4Runtime.computeHotExperts(9.8);
        check(hotP11 >= 24 && hotP11 <= 96, "Pixel 11 Pro hot experts must be LMKD-safe (got " + hotP11 + ")");
        int hotLow = Qwen4Runtime.computeHotExperts(4.6);
        check(hotLow >= 24 && hotLow <= 64, "Low-RAM hot experts must be bounded (got " + hotLow + ")");
        System.out.println("PASS (p11=" + hotP11 + ", low=" + hotLow + ")");
    }

    private static void testChatExportAndSaveLocation() throws Exception {
        System.out.print("[E2E] ChatExporter (.md + file copy) & custom image auto-save dir... ");
        ImageGenRuntime rt = new ImageGenRuntime();
        rt.setOutputDirPath("/sdcard/DCIM/QAI_Custom");
        check("/sdcard/DCIM/QAI_Custom".equals(rt.getOutputDirPath()), "custom auto-save dir must persist");

        File tmpDir = Files.createTempDirectory("qai_e2e_export").toFile();
        File mockImg = new File(tmpDir, "qai_test.png");
        Files.write(mockImg.toPath(), "PNGDATA".getBytes(StandardCharsets.UTF_8));

        File copyDir = new File(tmpDir, "downloads");
        File copied = ChatExporter.copyFileToDir(mockImg, copyDir);
        check(copied.isFile() && copied.length() == 7, "copyFileToDir must copy image cleanly");

        List<ChatExporter.ChatTurn> turns = java.util.Arrays.asList(
                new ChatExporter.ChatTurn("You", "Hello Qwen4", null, null),
                new ChatExporter.ChatTurn("Assistant", "Hi! Here is your image.", mockImg.getAbsolutePath(), "12.5 tok/s")
        );
        File mdFile = ChatExporter.exportMarkdown(turns, "QAI-P11", "Pixel 11 Pro", copyDir);
        check(mdFile.isFile() && mdFile.getName().endsWith(".md"), "Markdown export must create .md file");
        String md = Files.readString(mdFile.toPath(), StandardCharsets.UTF_8);
        check(md.contains("# QAI-P11 Chat Export") && md.contains("## You") && md.contains("Hello Qwen4")
                && md.contains("![Generated Image]("), "Markdown must contain headers, turns, and image link");

        mdFile.delete();
        copied.delete();
        copyDir.delete();
        mockImg.delete();
        tmpDir.delete();
        System.out.println("PASS");
    }

    public static void main(String[] args) throws Exception {
        testImageModelSelection();
        testHttpDownloadAndRedirect();
        testOpenAiServer();
        testRamBudgetSizing();
        testChatExportAndSaveLocation();
        System.out.println("\nAll Java E2E tests PASSED!");
    }
}
