nextflow.enable.types = true

process SPLIT_TRAIN_TEST {
    tag dataset_name
    conda "${moduleDir}/environment.yml"

    input:
    record(
        dataset_name: String,
        meta: Path,
        data: Path
    )

    stage:
    stageAs file("${moduleDir}/bin/split-train-test.py"), 'split-train-test.py'

    output:
    record(
        dataset_name: dataset_name,
        meta: meta,
        data_train: file('train.txt'),
        data_test: file('test.txt'),
    )

    script:
    """
    python3 split-train-test.py --data ${data}
    """
}
