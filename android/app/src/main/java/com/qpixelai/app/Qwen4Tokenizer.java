package com.qpixelai.app;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPInputStream;

/**
 * Real Qwen4 byte-level BPE tokenizer (loads qwen4_vocab.json.gz from APK assets).
 * Matches Qwen4's exact byte-to-unicode mapping, ignore_merges fast path, and special tokens.
 */
public class Qwen4Tokenizer {
    public static final int IM_START = 248045;
    public static final int IM_END   = 248046;
    public static final int NL       = 198;
    public static final int[] ROLE_SYSTEM = new int[] { IM_START, 8948, NL };
    public static final int[] ROLE_USER   = new int[] { IM_START, 846, NL };
    /* <|im_start|>assistant\n<think>\n\n</think>\n\n  (direct answer mode, fast) */
    public static final int[] ROLE_ASSIST = new int[] { IM_START, 74455, NL, 248068, 271, 248069, 271 };

    private static final String[] B2U = new String[256];
    private static final Map<Character, Integer> U2B = new HashMap<>(256);

    static {
        List<Integer> bs = new ArrayList<>(256);
        for (int i = 33; i <= 126; i++) bs.add(i);
        for (int i = 161; i <= 172; i++) bs.add(i);
        for (int i = 174; i <= 255; i++) bs.add(i);
        List<Integer> cs = new ArrayList<>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!bs.contains(b)) {
                bs.add(b);
                cs.add(256 + n);
                n++;
            }
        }
        for (int i = 0; i < bs.size(); i++) {
            char ch = (char) cs.get(i).intValue();
            B2U[bs.get(i)] = String.valueOf(ch);
            U2B.put(ch, bs.get(i));
        }
    }

    private static final Pattern PRE_RE = Pattern.compile(
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
            + "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
            + "|\\p{N}"
            + "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
            + "|\\s*[\\r\\n]+"
            + "|\\s+(?!\\S)"
            + "|\\s+"
    );

    private final String[] vocab;
    private final Map<String, Integer> pieceToId;
    private final Map<String, Integer> mergeRank;
    private final Set<Integer> specialIds;
    private final Map<String, int[]> bpeCache = new HashMap<>(4096);

    private Qwen4Tokenizer(String[] vocab, Map<String, Integer> pieceToId,
                           Map<String, Integer> mergeRank, Set<Integer> specialIds) {
        this.vocab = vocab;
        this.pieceToId = pieceToId;
        this.mergeRank = mergeRank;
        this.specialIds = specialIds;
    }

    public static Qwen4Tokenizer loadFromAssets(Context ctx, String assetName) throws Exception {
        StringBuilder sb = new StringBuilder(8 * 1024 * 1024);
        try (InputStream raw = ctx.getAssets().open(assetName);
             GZIPInputStream gz = new GZIPInputStream(raw, 65536);
             BufferedReader br = new BufferedReader(new InputStreamReader(gz, StandardCharsets.UTF_8), 65536)) {
            char[] buf = new char[32768];
            int n;
            while ((n = br.read(buf)) > 0) sb.append(buf, 0, n);
        }

        JSONObject root = new JSONObject(sb.toString());
        JSONArray tArr = root.getJSONArray("t");
        JSONArray mArr = root.getJSONArray("m");
        JSONArray sArr = root.optJSONArray("special");

        int vLen = tArr.length();
        String[] vocab = new String[vLen];
        Map<String, Integer> pieceToId = new HashMap<>(vLen * 2);
        for (int i = 0; i < vLen; i++) {
            String s = tArr.getString(i);
            vocab[i] = s;
            pieceToId.put(s, i);
        }

        int mLen = mArr.length();
        Map<String, Integer> mergeRank = new HashMap<>(mLen * 2);
        for (int i = 0; i < mLen; i++) {
            mergeRank.put(mArr.getString(i), i);
        }

        Set<Integer> specials = new HashSet<>();
        if (sArr != null) {
            for (int i = 0; i < sArr.length(); i++) specials.add(sArr.getInt(i));
        }
        return new Qwen4Tokenizer(vocab, pieceToId, mergeRank, specials);
    }

    private int[] bpe(String word) {
        Integer exact = pieceToId.get(word);
        if (exact != null) return new int[] { exact };

        int[] cached = bpeCache.get(word);
        if (cached != null) return cached;

        List<String> parts = new ArrayList<>(word.length());
        for (int i = 0; i < word.length(); i++) {
            parts.add(word.substring(i, i + 1));
        }

        while (parts.size() > 1) {
            int bestIdx = -1;
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i < parts.size() - 1; i++) {
                Integer r = mergeRank.get(parts.get(i) + " " + parts.get(i + 1));
                if (r != null && r < bestRank) {
                    bestRank = r;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;
            String merged = parts.get(bestIdx) + parts.get(bestIdx + 1);
            parts.set(bestIdx, merged);
            parts.remove(bestIdx + 1);
        }

        int[] out = new int[parts.size()];
        for (int i = 0; i < parts.size(); i++) {
            Integer id = pieceToId.get(parts.get(i));
            out[i] = (id != null) ? id : 0;
        }
        if (bpeCache.size() < 32768) bpeCache.put(word, out);
        return out;
    }

    public List<Integer> encode(String text) {
        List<Integer> out = new ArrayList<>();
        if (text == null || text.isEmpty()) return out;
        Matcher m = PRE_RE.matcher(text);
        StringBuilder mapped = new StringBuilder();
        while (m.find()) {
            byte[] utf8 = m.group().getBytes(StandardCharsets.UTF_8);
            mapped.setLength(0);
            for (byte b : utf8) {
                mapped.append(B2U[b & 0xFF]);
            }
            for (int id : bpe(mapped.toString())) {
                out.add(id);
            }
        }
        return out;
    }

    public byte[] tokenBytes(int id) {
        if (id < 0 || id >= vocab.length) return new byte[0];
        String s = vocab[id];
        if (s == null) return new byte[0];
        if (specialIds.contains(id)) return new byte[0]; /* Hide raw special tokens in UI */
        ByteArrayOutputStream bos = new ByteArrayOutputStream(s.length());
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            Integer b = U2B.get(ch);
            if (b != null) {
                bos.write(b);
            } else {
                byte[] fb = String.valueOf(ch).getBytes(StandardCharsets.UTF_8);
                bos.write(fb, 0, fb.length);
            }
        }
        return bos.toByteArray();
    }

    public String decode(List<Integer> ids) {
        ByteArrayOutputStream bos = new ByteArrayOutputStream(ids.size() * 4);
        for (int id : ids) {
            byte[] b = tokenBytes(id);
            bos.write(b, 0, b.length);
        }
        return new String(bos.toByteArray(), StandardCharsets.UTF_8);
    }

    public boolean isSpecial(int id) {
        return specialIds.contains(id) || id == IM_START || id == IM_END;
    }
}
