package com.qpixelai.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.net.nsd.NsdManager;
import android.net.nsd.NsdServiceInfo;
import android.os.Build;
import android.os.IBinder;

/**
 * Keeps QAI's local Qwen4 engine, OpenAI API server, and Wear OS NSD discovery
 * (`_qai._tcp.`) alive in the background so Wear OS watches can query the phone
 * anytime—even with the phone screen off.
 */
public class QaiForegroundService extends Service {
    private static final String CHANNEL_ID = "qai_assistant_channel";
    private static final int NOTIF_ID = 4201;
    public static final String ACTION_START = "com.qpixelai.app.START_BRIDGE";
    public static final String ACTION_STOP  = "com.qpixelai.app.STOP_BRIDGE";
    public static final String EXTRA_PORT   = "port";
    public static final String EXTRA_DEVICE = "device";

    private NsdManager nsdManager;
    private NsdManager.RegistrationListener regListener;
    private boolean registered = false;

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = (intent != null) ? intent.getAction() : ACTION_START;
        if (ACTION_STOP.equals(action)) {
            unregisterNsd();
            stopForeground(STOP_FOREGROUND_REMOVE);
            stopSelf();
            return START_NOT_STICKY;
        }

        int port = (intent != null) ? intent.getIntExtra(EXTRA_PORT, 8080) : 8080;
        String device = (intent != null && intent.getStringExtra(EXTRA_DEVICE) != null)
                ? intent.getStringExtra(EXTRA_DEVICE) : "QAI Phone";

        createChannel();
        PendingIntent pi = PendingIntent.getActivity(this, 0,
                new Intent(this, MainActivity.class),
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);

        Notification notif = new Notification.Builder(this, CHANNEL_ID)
                .setContentTitle("QAI Assistant & Wear OS Bridge")
                .setContentText("Listening on " + OpenAiServer.getLocalIpAddress() + ":" + port + " (" + device + ")")
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentIntent(pi)
                .setOngoing(true)
                .build();

        startForeground(NOTIF_ID, notif);
        registerNsd(port, device);
        return START_STICKY;
    }

    private void createChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel ch = new NotificationChannel(
                    CHANNEL_ID, "QAI Assistant Bridge", NotificationManager.IMPORTANCE_LOW);
            ch.setDescription("Keeps local Qwen4 AI & Wear OS watch bridge active");
            NotificationManager nm = getSystemService(NotificationManager.class);
            if (nm != null) nm.createNotificationChannel(ch);
        }
    }

    private void registerNsd(int port, String device) {
        unregisterNsd();
        try {
            nsdManager = (NsdManager) getSystemService(NSD_SERVICE);
            if (nsdManager == null) return;
            NsdServiceInfo info = new NsdServiceInfo();
            info.setServiceName("QAI-" + device.replaceAll("[^A-Za-z0-9]", ""));
            info.setServiceType("_qai._tcp.");
            info.setPort(port);

            regListener = new NsdManager.RegistrationListener() {
                @Override public void onServiceRegistered(NsdServiceInfo s) { registered = true; }
                @Override public void onRegistrationFailed(NsdServiceInfo s, int err) { registered = false; }
                @Override public void onServiceUnregistered(NsdServiceInfo s) { registered = false; }
                @Override public void onUnregistrationFailed(NsdServiceInfo s, int err) {}
            };
            nsdManager.registerService(info, NsdManager.PROTOCOL_DNS_SD, regListener);
        } catch (Exception ignored) {
        }
    }

    private void unregisterNsd() {
        if (nsdManager != null && regListener != null && registered) {
            try { nsdManager.unregisterService(regListener); } catch (Exception ignored) {}
        }
        registered = false;
    }

    @Override
    public void onDestroy() {
        unregisterNsd();
        super.onDestroy();
    }
}
