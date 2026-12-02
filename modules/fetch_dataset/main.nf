nextflow.enable.types = true

process FETCH_DATASET {
    tag dataset_name
    conda "${moduleDir}/environment.yml"

    input:
    dataset_name: String

    stage:
    stageAs file("${moduleDir}/bin/fetch-dataset.py"), 'fetch-dataset.py'

    output:
    record(
        dataset_name: dataset_name,
        meta: file('meta.json'),
        data: file('data.txt'),
    )

    script:
    """
    python3 fetch-dataset.py --name ${dataset_name}
    """
}
