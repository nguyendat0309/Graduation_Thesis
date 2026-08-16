# Data Layout

Datasets are not included in this repository. Place local datasets under `data/` or update the YAML configs to point to equivalent locations.

```text
data/
|-- RecoPlasmodium/
|   |-- detection/{train,val,test}/{images,labels}
|   |-- classification/{train,val,test}/{Cell_box,mask,Cell_label}
|   `-- full_pipeline/test/{images,labels}
|-- IML/
|   |-- detection/{train,val,test}/{images,labels}
|   |-- classification/{train,val,test}/{Cell_box,mask,Cell_label}
|   `-- full_pipeline/test/{images,labels}
|-- BBBC041/
|   |-- detection/{train,val,test}/{images,labels}
|   |-- classification/{train,val,test}/{Cell_box,mask,Cell_label}
|   `-- full_pipeline/test/{images,labels}
`-- BBBC041-Seg/
    |-- train/{images,masks}
    |-- val/{images,masks}
    `-- test/{images,masks}
```

Detection labels are YOLO-format files with one class: `rbc`.

Classification masks are binary cell masks. `Cell_label` contains the cell label used to derive Phase 1 and Phase 2 classes.

Full-pipeline labels are YOLO-format stage labels for evaluation only: `0 Healthy`, `1 Ring`, `2 Trophozoite`, `3 Schizont`, `4 Gametocyte`. They are separate from one-class detection labels.
