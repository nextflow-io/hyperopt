nextflow.enable.types = true

process TRAIN {
    tag "${dataset_name}/${model_type}"
    conda "${moduleDir}/environment.yml"

    input:
    record(
        dataset_name: String,
        meta: Path,
        data: Path,
        model_type: String
    )

    stage:
    stageAs file("${moduleDir}/bin/train.py"), 'train.py'

    output:
    record(
        dataset_name: dataset_name,
        model_type: model_type,
        model: file('model.pkl'),
        logs: file('train.log'),
    )

    script:
    """
    python3 train.py \
        --data       ${data} \
        --meta       ${meta} \
        --scaler     standard \
        --model-type ${model_type} \
        > train.log
    """
}
