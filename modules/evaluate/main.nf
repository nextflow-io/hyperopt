nextflow.enable.types = true

process EVALUATE {
    tag "${dataset_name}/${model_type}"
    conda "${moduleDir}/environment.yml"

    input:
    record(
        model_type: String,
        model: Path,
        dataset_name: String,
        data: Path,
        meta: Path
    )

    stage:
    stageAs file("${moduleDir}/bin/evaluate.py"), 'evaluate.py'

    output:
    record(
        model_type: model_type,
        dataset_name: dataset_name,
        score: fromJson(file('score.json')) as Map,
        logs: file('evaluate.log'),
    )

    script:
    """
    python3 evaluate.py \
        --model ${model} \
        --data  ${data} \
        --meta  ${meta} \
        > evaluate.log
    """
}

/*
 * Load data from a JSON file
 */
def fromJson(file: Path) {
    return new groovy.json.JsonSlurper().parse(file)
}
