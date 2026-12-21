#!/usr/bin/env bash
# Run from ocr/ under Linux. Stage new files in a fresh, absolute WORK; never replace a deployed file.
set -euo pipefail
: "${WORK:?set WORK to an absolute, fresh training directory}"
: "${FONT_DIR:?set FONT_DIR to the verified OFL directory}"
[[ "$WORK" == /* && -f field_distill/klein.lock.json && $# -gt 0 ]] || {
    echo "From ocr/: WORK=/path FONT_DIR=/fonts bash field_distill/recipe.sh PHASE ..." >&2
    exit 2
}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
unset OCR_FULL_INT8 OCR_SMART_SKIP OCR_EVIDENCE
W="$WORK"
P="$W/full/checkpoint.pt"
F="$W/fit"
MASK="${MASK:-0x55}"
FIELD_CHOICE="${FIELD_CHOICE:-extended_read}"
LINE_CHOICE="${LINE_CHOICE:-ruled}"
PRINT_CHOICE="${PRINT_CHOICE:-}"
CROP_CHOICE="${CROP_CHOICE:-flat}"
VISIBILITY="${VISIBILITY:-ink}"

prepare_data() {
    # sources.zip supplies risk/ and full/. parents/marks.pt is required only for verifiers.
    python -m field_distill.cache "$W/risk" "$W/train2/paper" --paper field_distill/material_bank --keep
    python -m field_distill.cache "$W/risk" "$W/train2/uniform"
    python -m field_distill.microprint "$W/smallprint" --workers 5
    python -m field_distill.contrast "$W/risk" "$W/contrast" --workers 4
    python -m field_distill.japanese "$W/jp/train"
    python -m field_distill.jp_scans "$W/jp/train" "$W/jp/scans"
    python -m field_distill.jp_scans "$W/jp/train" "$W/jp/flat" --uniform
    python -m field_distill.jp_extra "$W/jp/extra"
    python -m field_distill.jp_extra "$W/jp/context" --context --workers 5
    python -m field_distill.jp_press "$W/jp" --workers 6
    python -m field_distill.jp_singles "$W/jp"
    python -m field_distill.ink_grid "$W/jp" --workers 3
    python -m field_distill.reprint "$W/jp" --workers 4
    python -m field_distill.styles "$W/styles"
    python -m field_distill.reprint "$W/jp" --workers 3 --additional
    python -m field_distill.jp_marks "$W/jp" --workers 4
    python -m field_distill.pair_data "$W/glyphs" --extended
}

prepare_fit() {
    for s in calibrate tune; do
        [[ ! -e "$F/$s" ]] || { echo "Existing split $F/$s" >&2; return 2; }
        python -m field_audit.corpus "$F/$s" "$s"
    done
    for s in risk drill formatdev shapedev punctdev; do
        python -m field_distill.fixtures "$F" "$s"
    done
    python -m field_distill.jp_eval "$W/jp" dev --generate
    python -m field_distill.jp_widths "$W/jp" dev --generate
    python -m field_distill.jp_forms "$W/jp" dev --generate
    python -m field_distill.jp_short "$W/jp" dev --generate
}

field_arm() {
    local a="$1" data="$2"
    shift 2
    local path="$W/run/$a"
    python -u -m field_distill.train "$W/train2/$data" "$P" "$path" --arch full --workers 3 --context "$@"
    python -m field_audit.quantize "$path" --out "${path}_q"
    if [[ $a == balanced* ]]; then
        python -m field_audit.quantize "$path" --out "${path}_fpcount_q" --preserve-density
        python -m field_distill.count_bias --fit "$path" "${path}_fpcount_q" "${path}_countfit_q"
    fi
}

fine_arm() {
    field_arm "$1" paper --teacher "$P" --variety 0.50 --twins 0.40 \
        --steps 16000 --lr 0.00036 --weight 0.04 --microprint "$W/smallprint" --dose "$2"
}

field_runs() {
    local matched=(--variety 0.42 --twins 0.38 --steps 8000 --lr 0.00055)
    field_arm balanced paper "${matched[@]}" --teacher "$P"
    field_arm balanced_paper paper "${matched[@]}"
    field_arm balanced_uniform uniform "${matched[@]}"
    field_arm balanced_uniform_kd uniform "${matched[@]}" --teacher "$P"
    field_arm balanced_reference uniform "${matched[@]}" --reference-control
}

line_arm() {
    local a="$1" treatment="$2"
    shift 2
    python -u -m field_distill.jp_train "$W/jp/train" "$W/jp/$a" --arm "$treatment" \
        --scans --extra --steps 16000 --lr 0.00014 "$@"
    taskset "$MASK" python -m field_distill.jp_eval "$W/jp" dev --model "$W/jp/$a" --threads 4
    taskset "$MASK" python -m field_distill.jp_widths "$W/jp" dev --model "$W/jp/$a" --threads 4
}

line_runs() {
    line_arm augpaper_kd paper --kd
    line_arm augmix_kd mixed --kd
    line_arm augflat_kd uniform --kd
    line_arm augpaper paper
    line_arm augmix mixed
    line_arm augflat uniform
    line_arm augreference uniform --reference-control
    line_arm ctxmix_kd mixed --context --kd
    line_arm ctxmix mixed --context
    line_arm ctxflat_kd uniform --context --kd
    line_arm ctxflat uniform --context
    line_arm ctxreference uniform --context --reference-control
    long_line_arm sustained
    long_line_arm recaptured --press
    long_line_arm ruled --press --singles
    long_line_arm reinforced --press --singles
}

long_line_arm() {
    local a="$1" evaluator weight=0.36
    shift
    if [[ $a == reinforced ]]; then weight=1.4; fi
    python -u -m field_distill.jp_train "$W/jp/train" "$W/jp/$a" --arm mixed --scans --extra --context \
        --kd --steps 32000 --lr 0.00014 --weight "$weight" "$@"
    for evaluator in jp_eval jp_widths jp_short; do
        taskset "$MASK" python -m field_distill."$evaluator" "$W/jp" dev --model "$W/jp/$a" --threads 4
        taskset "$MASK" python -m field_distill."$evaluator" "$W/jp" dev --model "$W/jp/$a" --threads 4 --retry
    done
}

print_arm() {
    local a="$1" task
    shift
    python -u -m field_distill.printed "$W/jp" "$W/jp/$a" "$@"
    for task in jp_eval jp_widths jp_short; do
        taskset "$MASK" python -m field_distill."$task" "$W/jp" dev --model "$W/jp/$a" --threads 4
        taskset "$MASK" python -m field_distill."$task" "$W/jp" dev --model "$W/jp/$a" --threads 4 --retry
    done
}

fit_reader() {
    local p s tag m="$W/run/${FIELD_CHOICE}_q"
    local opts=()
    if [[ "$FIELD_CHOICE" == extended_read && "$VISIBILITY" != none ]]; then opts+=(--visibility "$VISIBILITY"); fi
    for p in commercial_int8 commercial; do
        mkdir -p "$F/$p"
        tag="${FIELD_CHOICE}_$p"
        for s in risk calibrate tune; do
            if [[ ! -f "$F/$p/$s.keyed.json" ]]; then
                taskset "$MASK" "${BIN:?set BIN to the absolute ocr-rs path}" run --ocr-dir "$PWD" \
                    --profile "$p" --workers 4 --field-source --table \
                    --keyed-json "$F/$p/$s.keyed.json" "$F/$s/"*.png
            fi
            python -m field_audit.collect "$F" "$s" --profile "$p" --lighting --model "$m/field.onnx" \
                --raw "$F/$p/$s.keyed.json" --output "$F/$s.$tag.jsonl"
        done
        python -m field_audit.fit "$F" --tag "$tag" --profile "$p" --model-dir "$m" --lighting "${opts[@]}"
    done
}

development() {
    # Only development ledgers can enter this stage. Do not pass any exam name.
    local p s result raw path="$W/selection/$FIELD_CHOICE" m
    [[ "$FIELD_CHOICE" == current || "$FIELD_CHOICE" == extended_read || "$FIELD_CHOICE" == screen || "$FIELD_CHOICE" == screen_more ]] || return 2
    local flags=(--recheck)
    if [[ "$FIELD_CHOICE" == current ]]; then
        m="models/field_clean"
    else
        m="$path/field_distilled"
        flags+=(--lighting)
        if [[ ! -f "$path/distilled.lock.json" ]]; then
            python -m field_distill.release "$W/run/${FIELD_CHOICE}_q" "$W/newmarks" "$W/extended" "$W/glyphs" "$m"
        fi
    fi
    for p in commercial_int8 commercial; do
        mkdir -p "$F/$p" "$path/$p"
        for s in drill formatdev shapedev punctdev; do
            raw="$F/$p/$s.keyed.json"
            result="$path/$p/$s"
            if [[ ! -f "$raw" ]]; then
                taskset "$MASK" "${BIN:?use ocr-rs}" run --ocr-dir "$PWD" --profile "$p" \
                    --workers 4 --field-source --table --keyed-json "$raw.part" "$F/$s/"*.png
                mv "$raw.part" "$raw"
            fi
            if [[ ! -f "$result.jsonl" ]]; then
                taskset "$MASK" python -m field_audit.collect "$F" "$s" --profile "$p" "${flags[@]}" \
                    --model "$m/field.onnx" --raw "$raw" --output "$result.jsonl.part"
                mv "$result.jsonl.part" "$result.jsonl"
            fi
            taskset "$MASK" python -m field_audit.evaluate "$F/$s" "$result.jsonl" \
                --risk "$m/risk_$p.json" --out "$result.json" --save-fields "$result.fields.json"
        done
    done
}

for stage in "$@"; do
    case "$stage" in
        generate)
            python -m field_distill.materials "$W/risk" "${KLEIN:?set KLEIN to the pinned local generator}" "$W/materials" --count 128
            python -m field_distill.paper "$W/risk" "$W/materials" "$W/bank"
            ;;
        data) prepare_data ;;
        splits) prepare_fit ;;
        fields) field_runs ;;
        extended)
            field_arm extended_read paper --teacher "$P" --variety 0.50 --twins 0.40 \
                --steps 16000 --lr 0.00036 --weight 0.04
            ;;
        small)
            fine_arm screen 8
            fine_arm screen_more 16
            ;;
        contrast)
            for loss in twin margin; do
                factor=0
                if [[ "$loss" == margin ]]; then factor=0.035; fi
                field_arm "contrast_$loss" paper --teacher "$P" --variety 0.50 --twins 0.40 \
                    --steps 16000 --lr 0.00036 --weight 0.04 --contrast "$W/contrast" --dose 16 --margin "$factor"
                python -m field_audit.quantize "$W/run/contrast_$loss" --out "$W/run/contrast_${loss}_fix" --preserve-density
                python -m field_distill.count_bias --fit "$W/run/contrast_$loss" "$W/run/contrast_${loss}_fix" "$W/run/contrast_${loss}_fit"
            done
            python -m field_distill.density_guard "$W" "$W/contrast-count-check.json" \
                --other contrast_margin_q --other contrast_margin_fix --other contrast_margin_fit \
                --other contrast_twin_q --other contrast_twin_fix --other contrast_twin_fit
            ;;
        lines) line_runs ;;
        printed)
            print_arm print_kd --kd
            print_arm print_plain
            ;;
        reprint)
            for mode in keep flat paper style varied marks6 marks12; do
                print_arm "print_$mode" --refine "$mode" --kd --steps 20000 --lr 0.00028
            done
            ;;
        print-mean)
            python -m field_distill.print_mean "$W/jp"
            for a in print_mean print_anchor; do
                for task in jp_eval jp_widths jp_short; do
                    taskset "$MASK" python -m field_distill."$task" "$W/jp" dev --model "$W/jp/$a" --threads 4
                    taskset "$MASK" python -m field_distill."$task" "$W/jp" dev --model "$W/jp/$a" --threads 4 --retry
                done
            done
            ;;
        choose-print)
            for a in kd plain keep flat paper style varied marks6 marks12 mean anchor; do
                taskset "$MASK" python -m field_distill.jp_forms "$W/jp" dev --binary "${BIN:?}" \
                    --dev-reader "$W/jp/print_$a" --out "$W/jp/forms_dev/print_${a}_forms.json"
            done
            python -m field_distill.print_selection "$W/jp"
            ;;
        verifiers)
            python -m field_distill.pair_train "$W/glyphs" "$W/extended" --extended --epochs 10
            python -m field_distill.refresh_marks "$W/parents/marks.pt" "$W/newmarks" --steps 8000 --workers 4
            python -m field_audit.calibrate_marks "$F" "$W/newmarks" --tail 0.005
            ;;
        fit) fit_reader ;;
        development) development ;;
        crop-data)
            taskset "$MASK" python -m field_distill.crop_fit "$W" risk drill formatdev shapedev punctdev
            taskset "$MASK" python -m field_distill.crop_press "$W"
            taskset "$MASK" python -m field_distill.crop_variety "$W"
            ;;
        crop-train)
            python -m field_distill.crop_train "$W" base visual_base flat paper visual_flat visual_paper varied broad visual_broad dev
            ;;
        stage)
            # Resolve the winner of this run before writing any model.
            python -m field_distill.print_selection "$W/jp"
            winner=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["chosen"])' "$W/jp/selection-frozen.json")
            if [[ -n "$PRINT_CHOICE" && "$PRINT_CHOICE" != "$winner" ]]; then
                echo "PRINT_CHOICE differs from the frozen development selection ($winner)" >&2
                exit 2
            fi
            PRINT_CHOICE="$winner"
            python -m field_distill.density_guard "$W" "$W/selected-count-check.json"
            python -m field_distill.release "$W/run/${FIELD_CHOICE}_q" "$W/newmarks" "$W/extended" "$W/glyphs" "$W/freeze/field_distilled"
            python -m field_distill.jp_release "$W/jp/$LINE_CHOICE" "$W/freeze/line_paper_clean"
            python -m field_distill.print_release "$W/jp/$PRINT_CHOICE" "$W/freeze/line_print_only"
            python -m field_distill.crop_release "$W" "$CROP_CHOICE" "$W/freeze/field_crops"
            ;;
        audit)
            python -m field_audit.verify --distilled --lines --printed-lines --crop-only --fonts --rust-bin "${BIN:?}"
            python -m unittest -q test_field_audit test_field_distill
            ;;
        freeze|prepare|line-test|field-test|forms|ablate|replay|typeset|crop)
            action=$stage
            if [[ $stage == line-test ]]; then action=lines; fi
            if [[ $stage == field-test ]]; then action=fields; fi
            taskset "$MASK" python -u -m field_distill.benchmark "$W" "$W/risk" "${BIN:?}" "$action"
            ;;
        report) python -m field_distill.report "$W" "$W/results.json" ;;
        *) echo "Unknown phase $stage" >&2; exit 2 ;;
    esac
done
