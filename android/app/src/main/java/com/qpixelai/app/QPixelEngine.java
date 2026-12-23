package com.qpixelai.app;

public class QPixelEngine {
    static {
        System.loadLibrary("qpixel_jni");
    }

    public static final int BACKEND_AUTO    = 0;
    public static final int BACKEND_CPU     = 1;
    public static final int BACKEND_NPU     = 2;
    public static final int BACKEND_NPU_SIM = 3;

    public static final int PROFILE_FULL_35B       = 0;
    public static final int PROFILE_PIXEL11_STREAM = 1;
    public static final int PROFILE_PIXEL11_PRUNED = 2;
    public static final int PROFILE_PIXEL11_TURBO  = 3;

    public interface TokenCallback {
        void onToken(String piece);
    }

    private long nativeHandle = 0;

    public synchronized boolean load(String modelPath, int ramBudgetMb, int backendMode, int numThreads) {
        unload();
        nativeHandle = nativeLoadModel(modelPath, ramBudgetMb, backendMode, numThreads);
        return nativeHandle != 0;
    }

    public synchronized void unload() {
        if (nativeHandle != 0) {
            nativeUnloadModel(nativeHandle);
            nativeHandle = 0;
        }
    }

    public boolean isLoaded() {
        return nativeHandle != 0;
    }

    public void cancel() {
        long h = nativeHandle;
        if (h != 0) nativeCancel(h);
    }

    public String generate(String prompt, int maxTokens, float temperature, TokenCallback callback) {
        long h = nativeHandle;
        if (h == 0) return "[Model not loaded]";
        return nativeGenerate(h, prompt, maxTokens, temperature, callback);
    }

    public String getTelemetry() {
        long h = nativeHandle;
        if (h == 0) return "No model loaded.";
        return nativeGetTelemetry(h);
    }

    public int getNumLayers() {
        long h = nativeHandle;
        return (h != 0) ? nativeClusterGetNumLayers(h) : 0;
    }

    public int serveShardWorker(String bindHost, int port, int layerStart, int layerEnd, int maxConnections) {
        long h = nativeHandle;
        if (h == 0) return -1;
        return nativeClusterServe(h, bindHost, port, layerStart, layerEnd, maxConnections);
    }

    public String generateSharded(int leaderLayerEnd, String[] hosts, int[] ports,
                                  int[] layerStarts, int[] layerEnds,
                                  String prompt, int maxTokens, float temperature) {
        long h = nativeHandle;
        if (h == 0) return "[Model not loaded]";
        return nativeClusterGenerate(h, leaderLayerEnd, hosts, ports, layerStarts, layerEnds,
                prompt, maxTokens, temperature);
    }

    public static String getPixel11Plan(int profileId) {
        return nativeGetPixel11Plan(profileId);
    }

    private native long nativeLoadModel(String modelPath, int ramBudgetMb, int backendMode, int numThreads);
    private native void nativeUnloadModel(long handle);
    private native void nativeCancel(long handle);
    private native String nativeGenerate(long handle, String prompt, int maxTokens, float temperature, TokenCallback callback);
    private native String nativeGetTelemetry(long handle);
    private native int nativeClusterGetNumLayers(long handle);
    private native int nativeClusterServe(long handle, String bindHost, int port, int layerStart, int layerEnd, int maxConnections);
    private native String nativeClusterGenerate(long handle, int leaderLayerEnd, String[] hosts, int[] ports,
                                                int[] layerStarts, int[] layerEnds, String prompt, int maxTokens, float temperature);
    private static native String nativeGetPixel11Plan(int profileId);
}
