/*
 * wubu_cli_wiring.c -- Shared live-CLI execution paths for the Phase 8 NeMo
 * SLERM modules.  See include/wubu_cli_wiring.h.
 */
#include "wubu_cli_wiring.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

void wubu_cli_synth_tone(double *buffer, uint32_t count, double sample_rate,
                         uint64_t seed)
{
    if (!buffer || count == 0u || !(sample_rate > 0.0)) return;
    const double pi = acos(-1.0);
    double phase = (double)(seed % 1000u) * 0.001;
    for (uint32_t index = 0u; index < count; index++) {
        double t = (double)index / sample_rate;
        double envelope = 0.55 + 0.25 * sin(2.0 * pi * 3.0 * t + phase);
        double value = 0.5 * sin(2.0 * pi * 220.0 * t + phase) +
                       0.3 * sin(2.0 * pi * 440.0 * t + 0.4 + phase) +
                       0.2 * sin(2.0 * pi * 660.0 * t + 1.1 + phase);
        buffer[index] = envelope * value;
    }
}

void wubu_cli_gym_apply_max_bn2(WuBuNemoGymConfig *cfg, double max_bn2)
{
    if (!cfg || !(max_bn2 > 0.0) || !(max_bn2 < 1.0)) return;
    double old_max = cfg->max_bn2 > 0.0 ? cfg->max_bn2 : max_bn2;
    double ratio = max_bn2 / old_max;
    for (uint32_t i = 0u; i < WUBU_GYM_NEST_MAX; i++) {
        cfg->nesting[i] *= ratio;
    }
    cfg->max_bn2 = max_bn2;
}

int wubu_cli_run_nemo_gym(const WuBuNemoGymConfig *cfg, int mode, FILE *out)
{
    if (!cfg) return 2;
    FILE *sink = out ? out : stdout;
    char err[WUBU_GYM_ERRBUF];
    err[0] = '\0';
    int rc = wubu_nemo_gym_validate_config(cfg, err, sizeof(err));
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "ERROR: invalid nemo-gym config: %s\n",
                err[0] ? err : "configuration rejected");
        return 2;
    }

    WuBuGymTaskSet train;
    WuBuGymTaskSet heldout;
    rc = wubu_gym_task_set_generate(&train, cfg, cfg->train_seed, cfg->train_tasks);
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "ERROR: nemo-gym train task generation failed rc=%d\n", rc);
        return 3;
    }
    rc = wubu_gym_task_set_generate(&heldout, cfg, cfg->heldout_seed,
                                    cfg->heldout_tasks);
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "ERROR: nemo-gym held-out task generation failed rc=%d\n", rc);
        return 3;
    }
    size_t overlap = 0u;
    rc = wubu_gym_task_sets_disjoint(&train, &heldout, &overlap);
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "ERROR: nemo-gym leakage: %zu overlapping task ids\n", overlap);
        return 1;
    }

    WuBuGymKnobs knobs;
    wubu_gym_knobs_from_config(cfg, &knobs);

    switch (mode) {
    case WUBU_CLI_GYM_MODE_EVAL: {
        WuBuGymPolicy pol;
        memset(&pol, 0, sizeof(pol));
        pol.name = "solver";
        wubu_gym_knobs_from_config(cfg, &pol.knobs);
        pol.skill = 1u;
        pol.resilience = WUBU_GYM_RESILIENT_ALL;
        pol.perturb = WUBU_GYM_PERTURB_NONE;
        WuBuGymEvalReport rep;
        rc = wubu_gym_eval_policy(cfg, &pol, &heldout, NULL, &rep);
        (void)wubu_gym_write_eval_json(sink, cfg, &rep);
        fflush(sink);
        int ok = (rc == WUBU_GYM_OK && rep.finite && rep.solved == rep.n_tasks);
        fprintf(stderr, "[WuBu nemo-gym] mode=eval tasks=%u solved=%u "
                "max_bn2=%.6f skill_gain=%.4f ok=%d\n",
                rep.n_tasks, rep.solved, rep.max_bn2, rep.skill_gain, ok);
        return ok ? 0 : 1;
    }
    case WUBU_CLI_GYM_MODE_EXPERIMENT: {
        WuBuGymExperimentReport rep;
        rc = wubu_gym_auto_experiment(cfg, &train, &heldout, &rep);
        (void)wubu_gym_write_experiment_json(sink, cfg, &rep);
        fflush(sink);
        int ok = (rc == WUBU_GYM_OK && rep.verified_gain && rep.finite);
        fprintf(stderr, "[WuBu nemo-gym] mode=experiment rounds=%u accepted=%u "
                "rejected=%u gain=%.4f verified=%d ok=%d\n",
                rep.rounds, rep.accepted, rep.rejected, rep.gain,
                rep.verified_gain ? 1 : 0, ok);
        return ok ? 0 : 1;
    }
    case WUBU_CLI_GYM_MODE_HARDEN: {
        WuBuGymHardenReport rep;
        rc = wubu_gym_harden(cfg, &knobs, &rep);
        (void)wubu_gym_write_harden_json(sink, &rep);
        fflush(sink);
        int ok = (rc == WUBU_GYM_OK && rep.finite);
        fprintf(stderr, "[WuBu nemo-gym] mode=harden episodes=%u charges=%u "
                "confirmed=%u rebutted=%u ok=%d\n",
                rep.episodes, rep.n_charges, rep.confirmed_weaknesses,
                rep.rebutted, ok);
        return ok ? 0 : 1;
    }
    default:
        fprintf(stderr, "ERROR: unknown nemo-gym mode %d\n", mode);
        return 2;
    }
}

static void json_write_string(FILE *f, const char *s)
{
    if (!s) s = "";
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (*p < 0x20u) fprintf(f, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, f);
            break;
        }
    }
    fputc('"', f);
}

int wubu_cli_run_nemo_guard(const WuBuGuardPolicy *policy,
                            const char *text, FILE *out)
{
    if (!policy || !text) return 2;
    FILE *sink = out ? out : stdout;
    int pv = wubu_guard_policy_validate(policy);
    if (pv != 0) {
        fprintf(stderr, "ERROR: invalid nemo-guard policy rc=%d\n", pv);
        return 2;
    }
    size_t in_len = strlen(text);
    size_t cap = in_len * 4u + 256u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        fprintf(stderr, "ERROR: nemo-guard out of memory\n");
        return 1;
    }
    WuBuGuardDecision dec;
    memset(&dec, 0, sizeof(dec));
    int rc = wubu_guard_apply_text(policy, text, buf, cap, &dec);
    if (rc != 0) {
        fprintf(stderr, "ERROR: nemo-guard evaluation failed rc=%d\n", rc);
        free(buf);
        return 1;
    }
    const char *act = dec.action == WUBU_GUARD_BLOCK ? "block"
                    : dec.action == WUBU_GUARD_REWRITE ? "rewrite" : "allow";
    fprintf(sink, "{\"schema\":\"wubu.nemo_guard.cli/1\",\"action\":\"%s\","
            "\"rail_index\":%d,\"rail_kind\":%u,\"radius\":%.9g,"
            "\"angle\":%.9g,\"max_bn2\":%.9g,\"rail_evaluations\":%u,"
            "\"text\":", act, (int)dec.rail_index, dec.rail_kind,
            dec.radius, dec.angle, dec.max_bn2, dec.rail_evaluations);
    json_write_string(sink, buf);
    fprintf(sink, "}\n");
    fflush(sink);
    fprintf(stderr, "[WuBu nemo-guard] action=%s rail=%d kind=%u "
            "radius=%.6f max_bn2=%.6f evaluations=%u ok=%d\n",
            act, (int)dec.rail_index, dec.rail_kind, dec.radius,
            dec.max_bn2, dec.rail_evaluations,
            dec.action == WUBU_GUARD_BLOCK ? 0 : 1);
    free(buf);
    return dec.action == WUBU_GUARD_BLOCK ? 2 : 0;
}

int wubu_cli_run_nemo_speech(const WuBuSpeechCfg *cfg, uint32_t frames,
                             FILE *out)
{
    if (!cfg || frames == 0u) return 2;
    FILE *sink = out ? out : stdout;
    int vrc = wubu_speech_cfg_validate(cfg);
    if (vrc != WUBU_SPEECH_OK) {
        fprintf(stderr, "ERROR: invalid nemo-speech config rc=%d\n", vrc);
        return 2;
    }

    WuBuSpeechStream stream;
    int irc = wubu_speech_stream_init(&stream, cfg);
    if (irc != WUBU_SPEECH_OK) {
        fprintf(stderr, "ERROR: nemo-speech stream init failed rc=%d\n", irc);
        return 1;
    }

    size_t total = (size_t)frames * (size_t)cfg->hop_len;
    double *signal = (double *)calloc(total, sizeof(double));
    double *recon = (double *)calloc(total + (size_t)cfg->frame_len,
                                     sizeof(double));
    if (!signal || !recon) {
        fprintf(stderr, "ERROR: nemo-speech out of memory\n");
        free(signal);
        free(recon);
        wubu_speech_stream_destroy(&stream);
        return 1;
    }
    wubu_cli_synth_tone(signal, (uint32_t)total, (double)cfg->sample_rate,
                        cfg->seed);

    WuBuVoiceTurn turn;
    memset(&turn, 0, sizeof(turn));
    bool turn_ready = (wubu_voice_turn_init(&turn, cfg, NULL) == WUBU_SPEECH_OK);

    uint32_t out_total = 0u;
    uint32_t voiced_frames = 0u;
    uint32_t transitions = 0u;
    uint32_t barge_in_events = 0u;
    bool was_speech = false;
    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));

    for (uint32_t pos = 0u; pos < frames; pos++) {
        uint32_t got = 0u;
        int frc = wubu_speech_stream_feed(&stream, signal + (size_t)pos * cfg->hop_len,
                                          cfg->hop_len,
                                          recon + out_total, cfg->hop_len,
                                          &got, &info);
        if (frc != WUBU_SPEECH_OK) {
            fprintf(stderr, "ERROR: nemo-speech feed failed rc=%d at frame=%u\n",
                    frc, pos);
            free(signal);
            free(recon);
            wubu_speech_stream_destroy(&stream);
            return 1;
        }
        out_total += got;
        if (info.speech) voiced_frames++;
        if (info.speech != was_speech) transitions++;
        was_speech = info.speech;

        if (turn_ready) {
            WuBuSpeechEvent ev = WUBU_SPEECH_EVENT_NONE;
            int trc = wubu_voice_turn_on_frame(&turn, &info, &ev);
            if (trc == WUBU_SPEECH_ESTALL) {
                barge_in_events += turn.barge_in_events;
            } else if (trc == WUBU_SPEECH_OK) {
                if (ev == WUBU_SPEECH_EVENT_BARGE_IN) barge_in_events++;
                if (ev == WUBU_SPEECH_EVENT_SPEECH_END) {
                    int64_t value = 0;
                    (void)wubu_voice_turn_commit(&turn, &value);
                }
            }
        }
    }

    uint32_t flushed = 0u;
    int frc = wubu_speech_stream_flush(&stream, recon + out_total,
                                       cfg->frame_len, &flushed, &info);
    if (frc == WUBU_SPEECH_OK) out_total += flushed;
    if (turn_ready && turn.user_speaking) {
        int64_t value = 0;
        (void)wubu_voice_turn_commit(&turn, &value);
    }

    double snr_db = wubu_speech_snr_db(signal, recon, total);
    int snr_ok = wubu_speech_snr_ok(cfg, signal, recon, total);
    double audio_seconds = (double)total / (double)cfg->sample_rate;
    double rtf = audio_seconds > 0.0 ? stream.process_seconds / audio_seconds : 0.0;
    int bn2_ok = isfinite(stream.max_bn2) && stream.max_bn2 < cfg->max_bn2;
    int rtf_ok = isfinite(rtf) && rtf <= cfg->max_rtf;
    int tool_ok = turn_ready && turn.tool_turns_accepted >= 1u &&
                  turn.tool_turns_rejected == 0u;
    int finite_ok = isfinite(snr_db) && isfinite(stream.max_bn2) &&
                    isfinite(rtf);
    int ok = snr_ok && bn2_ok && rtf_ok && tool_ok && finite_ok;
    if (barge_in_events == 0u) barge_in_events = turn.barge_in_events;

    fprintf(sink, "[WuBu nemo-speech] frames=%u samples=%u snr_db=%.2f "
            "rtf=%.4f max_bn2=%.6f vad_voiced=%u speech_transitions=%u "
            "barge_in=%u tool_submitted=%u tool_accepted=%u tool_rejected=%u "
            "tool_value=%lld ok=%d\n",
            frames, (unsigned)total, snr_db, rtf, stream.max_bn2,
            voiced_frames, transitions, barge_in_events,
            turn.tool_turns_submitted, turn.tool_turns_accepted,
            turn.tool_turns_rejected, (long long)turn.last_tool_value, ok);
    fflush(sink);

    free(signal);
    free(recon);
    wubu_speech_stream_destroy(&stream);
    return ok ? 0 : 1;
}

int wubu_cli_run_nemo_curator(const WuBuNemoConfig *cfg,
                              FILE *in, FILE *out, FILE *stats_out)
{
    if (!cfg || !in || !out) return 2;
    FILE *stats = stats_out ? stats_out : stderr;
    if (wubu_nemo_config_valid(cfg) != 1) {
        fprintf(stderr, "ERROR: invalid nemo-curator configuration\n");
        return 2;
    }
    WuBuNemoStreamStats cs;
    memset(&cs, 0, sizeof(cs));
    int rc = wubu_nemo_stream_filter(in, out, cfg, &cs);
    if (rc != 0) {
        fprintf(stderr, "ERROR: nemo-curator stream filter failed rc=%d\n", rc);
        return 1;
    }
    size_t pii_redacted = cs.pii.emails + cs.pii.phones + cs.pii.keys +
                          cs.pii.tokens + cs.pii.ssns;
    int ok = (cs.pii.leaks == 0u);
    fprintf(stats, "[WuBu nemo-curator] lines_in=%zu lines_out=%zu "
            "duplicates=%zu low_quality=%zu pii_redacted=%zu "
            "pii_emails=%zu pii_phones=%zu pii_keys=%zu pii_tokens=%zu "
            "pii_ssns=%zu leaks=%zu ok=%d\n",
            cs.lines_in, cs.lines_out, cs.duplicates, cs.low_quality,
            pii_redacted, cs.pii.emails, cs.pii.phones, cs.pii.keys,
            cs.pii.tokens, cs.pii.ssns, cs.pii.leaks, ok);
    fflush(stats);
    return ok ? 0 : 1;
}

static int read_file_into_memory(const char *path, char **out_data, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -1; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return -1; }
    size_t got = sz > 0 ? fread(buf, 1u, (size_t)sz, fp) : 0u;
    fclose(fp);
    buf[got] = '\0';
    *out_data = buf;
    *out_len = got;
    return 0;
}

static int extract_schema(const char *doc, char *out, size_t cap)
{
    if (!doc || !out || cap == 0u) return -1;
    out[0] = '\0';
    const char *key = strstr(doc, "\"schema\"");
    if (!key) return -1;
    const char *colon = strchr(key, ':');
    if (!colon) return -1;
    const char *q = strchr(colon, '"');
    if (!q) return -1;
    q++;
    size_t used = 0u;
    while (*q && *q != '"' && used + 1u < cap) {
        out[used++] = *q++;
    }
    out[used] = '\0';
    return used > 0u ? 0 : -1;
}

static int filter_jsonl_report(char *doc, size_t len, char **filtered,
                               size_t *filtered_len, int *n_json,
                               int *all_have_schema, char *schema,
                               size_t schema_cap)
{
    *filtered = NULL;
    *filtered_len = 0u;
    *n_json = 0;
    *all_have_schema = 1;
    if (schema && schema_cap > 0u) schema[0] = '\0';
    char *buf = (char *)malloc(len + 2u);
    if (!buf) return -1;
    size_t used = 0u;
    size_t pos = 0u;
    while (pos < len) {
        size_t end = pos;
        while (end < len && doc[end] != '\n') end++;
        char saved = doc[end];
        doc[end] = '\0';
        const char *line = doc + pos;
        while (*line == ' ' || *line == '\t' || *line == '\r') line++;
        if (line[0] == '{') {
            (*n_json)++;
            int has = (strstr(line, "\"schema\"") != NULL);
            if (!has) *all_have_schema = 0;
            if (has && schema && schema_cap > 0u && schema[0] == '\0') {
                (void)extract_schema(line, schema, schema_cap);
            }
            size_t ll = strlen(line);
            memcpy(buf + used, line, ll);
            used += ll;
            buf[used++] = '\n';
        }
        doc[end] = saved;
        pos = end + (end < len ? 1u : 0u);
    }
    buf[used] = '\0';
    *filtered = buf;
    *filtered_len = used;
    return 0;
}

int wubu_cli_run_teacher_pool(const char *script, const char *workflow,
                              const char *json_out, const char *secrets_file,
                              bool no_secrets_file, FILE *out)
{
    if (!script || !workflow || workflow[0] == '\0') {
        fprintf(stderr, "ERROR: --teacher-pool requires a workflow (status|doctor|ecosystem)\n");
        return 2;
    }
    int is_ecosystem = strcmp(workflow, "ecosystem") == 0;
    int is_status = strcmp(workflow, "status") == 0;
    int is_doctor = strcmp(workflow, "doctor") == 0;
    if (!is_ecosystem && !is_status && !is_doctor) {
        fprintf(stderr, "ERROR: unsupported --teacher-pool workflow '%s'"
                " (expected status|doctor|ecosystem)\n", workflow);
        return 2;
    }
    FILE *sink = out ? out : stdout;

    /* status/doctor honour --json-out; ecosystem streams JSONL on stdout, so
     * always capture that into a temp file and filter/relay it ourselves. */
    char temp_path[] = "/tmp/wubu_teacher_pool_XXXXXX";
    const char *target = NULL;
    bool using_temp = false;
    int fd = mkstemp(temp_path);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot create teacher-pool temp file\n");
        return 1;
    }
    close(fd);
    using_temp = true;
    if (!is_ecosystem && json_out) {
        target = json_out;
        unlink(temp_path);
        using_temp = false;
    } else {
        target = temp_path;
    }

    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "ERROR: cannot fork for teacher pool\n");
        if (using_temp) unlink(temp_path);
        return 1;
    }
    if (pid == 0) {
        const char *argv[16];
        int n = 0;
        argv[n++] = "python3";
        argv[n++] = script;
        argv[n++] = workflow;
        if (is_ecosystem) {
            FILE *capture = freopen(target, "w", stdout);
            (void)capture;
        } else {
            FILE *quiet = freopen("/dev/null", "w", stdout);
            (void)quiet;
            argv[n++] = "--json-out";
            argv[n++] = target;
        }
        if (no_secrets_file) {
            argv[n++] = "--no-secrets-file";
        } else if (secrets_file && secrets_file[0]) {
            argv[n++] = "--secrets-file";
            argv[n++] = secrets_file;
        }
        argv[n] = NULL;
        execvp(argv[0], (char *const *)argv);
        _exit(127);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) break;
    }
    int child_rc = 1;
    if (WIFEXITED(status)) child_rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) child_rc = 128 + WTERMSIG(status);

    char *doc = NULL;
    size_t doc_len = 0u;
    if (read_file_into_memory(target, &doc, &doc_len) != 0 || doc_len == 0u) {
        fprintf(stderr, "ERROR: teacher-pool produced no report (script=%s workflow=%s)\n",
                script, workflow);
        free(doc);
        if (using_temp) unlink(temp_path);
        return child_rc == 0 ? 1 : child_rc;
    }

    char schema[128];
    schema[0] = '\0';
    int ok = 0;
    int n_json = 0;
    if (is_ecosystem) {
        char *filtered = NULL;
        size_t filtered_len = 0u;
        int all_schema = 0;
        if (filter_jsonl_report(doc, doc_len, &filtered, &filtered_len,
                                &n_json, &all_schema, schema,
                                sizeof(schema)) != 0) {
            fprintf(stderr, "ERROR: teacher-pool out of memory\n");
            free(doc);
            if (using_temp) unlink(temp_path);
            return 1;
        }
        ok = (child_rc == 0 && n_json > 0 && all_schema);
        if (json_out) {
            FILE *jf = fopen(json_out, "w");
            if (!jf) {
                fprintf(stderr, "ERROR: cannot write teacher-pool json %s\n", json_out);
                free(filtered);
                free(doc);
                if (using_temp) unlink(temp_path);
                return 1;
            }
            fwrite(filtered, 1u, filtered_len, jf);
            fclose(jf);
        } else if (filtered_len > 0u) {
            fwrite(filtered, 1u, filtered_len, sink);
            fflush(sink);
        }
        free(filtered);
    } else {
        int schema_ok = (extract_schema(doc, schema, sizeof(schema)) == 0);
        ok = (child_rc == 0 && schema_ok);
        if (!json_out) {
            fwrite(doc, 1u, doc_len, sink);
            if (doc_len == 0u || doc[doc_len - 1u] != '\n') fputc('\n', sink);
            fflush(sink);
        }
        if (!schema_ok) schema[0] = '\0';
    }
    fprintf(stderr, "[WuBu teacher-pool] workflow=%s exit=%d schema=%s "
            "bytes=%zu ok=%d\n",
            workflow, child_rc, schema[0] ? schema : "invalid", doc_len, ok);
    free(doc);
    if (using_temp) unlink(temp_path);
    return ok ? 0 : (child_rc != 0 ? child_rc : 1);
}
