nextflow.enable.types = true

process VISUALIZE {
    tag data.name
    conda "${moduleDir}/environment.yml"

    input:
    record(
        dataset_name: String,
        meta: Path,
        data: Path
    )

    stage:
    stageAs file("${moduleDir}/bin/visualize.py"), 'visualize.py'

    output:
    record(
        dataset_name: dataset_name,
        meta: meta,
        data: data,
        plot: file('*.png'),
    )

    script:
    """
    python3 visualize.py \
        --data    ${data} \
        --meta    ${meta} \
        --outfile `basename ${data} .txt`.png
    """
}
