# Omni-Reason task catalog

Browse 340 tasks by capability. Counts refer to the released Data collection; Main/Transfer indicate task membership. [Download Data](README.md) · [Benchmark](../benchmark/README.md) · [Build new data](../pipelines/templates/README.md).

Each implementation guide lists its capability, sub-capability, observed scene domains and Task Core for [GPT-as-Judge](../benchmark/judge/README.md). Domains describe annotated examples, may overlap, and do not exhaustively characterize the full collection or limit model applicability.

## Future Prediction & Conditioned Action

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_391` | [Language grounded multi object grasp video generation](../pipelines/tasks/rv2v/Task_391/README.md) | Main | 3,116 |
| `rv2v:Task_453` | [LeWM PushT goal conditioned video rollout](../pipelines/tasks/rv2v/Task_453/README.md) | Main | 18,592 |
| `rv2v:Task_455` | [OGBench cube goal conditioned manipulation rollout](../pipelines/tasks/rv2v/Task_455/README.md) | Transfer | 5,650 |
| `rv2v:Task_470` | [PLDM TwoRooms goal conditioned rollout](../pipelines/tasks/rv2v/Task_470/README.md) | Main | 3,707 |
| `rv2v:Task_488` | [Urban traffic flow nowcasting](../pipelines/tasks/rv2v/Task_488/README.md) | Transfer | 684,621 |
| `rv2v:Task_631` | [AV2 multiview RGB and map to future 3D scene evolution](../pipelines/tasks/rv2v/Task_631/README.md) | Transfer | 1,697 |
| `rv2v:Task_681` | [AgiBot goal image conditioned short horizon rollout](../pipelines/tasks/rv2v/Task_681/README.md) | Transfer | 891,595 |
| `tv2v:Task_102` | [Near field obstacle warning](../pipelines/tasks/tv2v/Task_102/README.md) | Transfer | 32 |
| `tv2v:Task_131` | [Robot table manipulation prediction](../pipelines/tasks/tv2v/Task_131/README.md) | Main | 27,486 |
| `tv2v:Task_17` | [Billiard trajectory prediction](../pipelines/tasks/tv2v/Task_17/README.md) | Main | 2,000 |
| `tv2v:Task_234` | [Action conditioned continuation](../pipelines/tasks/tv2v/Task_234/README.md) | Main | 193,690 |
| `tv2v:Task_242` | [Radar precipitation nowcasting](../pipelines/tasks/tv2v/Task_242/README.md) | Main | 55,882 |
| `tv2v:Task_249` | [Next active object anticipation](../pipelines/tasks/tv2v/Task_249/README.md) | Transfer | 121,351 |
| `tv2v:Task_275` | [Action conditioned bimanual manipulation video continuation](../pipelines/tasks/tv2v/Task_275/README.md) | Main | 351 |
| `tv2v:Task_279` | [Multiview state conditioned robot operation continuation](../pipelines/tasks/tv2v/Task_279/README.md) | Transfer | 16,130 |
| `tv2v:Task_293` | [Action conditioned multiview robot world rollout](../pipelines/tasks/tv2v/Task_293/README.md) | Transfer | 7,984 |
| `tv2v:Task_298` | [DROID language conditioned robot task completion](../pipelines/tasks/tv2v/Task_298/README.md) | Main | 2,297 |
| `tv2v:Task_332` | [Raw physics video to goal force causal overlay visualization](../pipelines/tasks/tv2v/Task_332/README.md) | Main | 7,492 |
| `tv2v:Task_37` | [Crop growth intervention](../pipelines/tasks/tv2v/Task_37/README.md) | Transfer | 926 |
| `tv2v:Task_40` | [Metamorphic timelapse prediction](../pipelines/tasks/tv2v/Task_40/README.md) | Transfer | 962 |
| `tv2v:Task_408` | [Buoyancy float sink prediction](../pipelines/tasks/tv2v/Task_408/README.md) | Main | 10,000 |
| `tv2v:Task_409` | [Communicating vessels water level](../pipelines/tasks/tv2v/Task_409/README.md) | Main | 10,000 |
| `tv2v:Task_419` | [MRMS radar precipitation nowcasting](../pipelines/tasks/tv2v/Task_419/README.md) | Main | 24 |
| `tv2v:Task_438` | [Time to collision risk visualization](../pipelines/tasks/tv2v/Task_438/README.md) | Transfer | 2,544 |
| `tv2v:Task_454` | [LIBERO language conditioned video continuation](../pipelines/tasks/tv2v/Task_454/README.md) | Main | 6,500 |
| `tv2v:Task_486` | [Mobile UI next action prediction](../pipelines/tasks/tv2v/Task_486/README.md) | Transfer | 1,450,058 |
| `tv2v:Task_495` | [Synthetic room camera history to immediate future video](../pipelines/tasks/tv2v/Task_495/README.md) | Main | 140,000 |
| `tv2v:Task_496` | [Locomotion RGB history to immediate future video](../pipelines/tasks/tv2v/Task_496/README.md) | Main | 131,286 |
| `tv2v:Task_498` | [FineGym subaction phase continuation](../pipelines/tasks/tv2v/Task_498/README.md) | Transfer | 2,853 |
| `tv2v:Task_501` | [Nexar dashcam pre event continuation](../pipelines/tasks/tv2v/Task_501/README.md) | Transfer | 1,500 |
| `tv2v:Task_534` | [Global shallow water height anomaly rollout forecasting](../pipelines/tasks/tv2v/Task_534/README.md) | Transfer | 8,400 |
| `tv2v:Task_598` | [Adsorbate catalyst relaxation continuation](../pipelines/tasks/tv2v/Task_598/README.md) | Transfer | 8,758 |
| `tv2v:Task_60` | [TCOW occlusion state completion](../pipelines/tasks/tv2v/Task_60/README.md) | Transfer | 31 |
| `tv2v:Task_649` | [AVA-Kinetics action continuation](../pipelines/tasks/tv2v/Task_649/README.md) | Transfer | 8 |
| `tv2v:Task_695` | [Gaze conditioned egocentric interaction continuation](../pipelines/tasks/tv2v/Task_695/README.md) | Transfer | 7,489 |
| `tv2v:Task_696` | [Instruction conditioned procedural execution outcome continuation](../pipelines/tasks/tv2v/Task_696/README.md) | Transfer | 4,679 |
| `tv2v:Task_697` | [Pre failure unintentional aftermath continuation](../pipelines/tasks/tv2v/Task_697/README.md) | Transfer | 508 |
| `tv2v:Task_74` | [Timelapse prediction](../pipelines/tasks/tv2v/Task_74/README.md) | Transfer | 785 |
| `tv2v:Task_83` | [Fire smoke spread evolution](../pipelines/tasks/tv2v/Task_83/README.md) | Transfer | 182 |

## Content & Appearance Editing

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_320` | [URDF conditioned egocentric human to robot video editing](../pipelines/tasks/rv2v/Task_320/README.md) | Main | 10,000 |
| `rv2v:Task_479` | [Reference guided progressive makeup transfer](../pipelines/tasks/rv2v/Task_479/README.md) | Main | 2,184 |
| `rv2v:Task_588` | [Reference anchored world surface decal propagation](../pipelines/tasks/rv2v/Task_588/README.md) | Transfer | 4,149 |
| `rv2v:Task_7` | [Reference guided global style transfer](../pipelines/tasks/rv2v/Task_7/README.md) | Transfer | 79,337 |
| `tv2v:Task_15` | [Background replacement](../pipelines/tasks/tv2v/Task_15/README.md) | Transfer | 89 |
| `tv2v:Task_151` | [Instruction guided video object addition](../pipelines/tasks/tv2v/Task_151/README.md) | Main | 115,645 |
| `tv2v:Task_152` | [Instruction-guided video object removal](../pipelines/tasks/tv2v/Task_152/README.md) | Main | 121,541 |
| `tv2v:Task_153` | [Instruction guided video object replacement](../pipelines/tasks/tv2v/Task_153/README.md) | Main | 156,678 |
| `tv2v:Task_154` | [Instruction guided video stylization](../pipelines/tasks/tv2v/Task_154/README.md) | Main | 130,657 |
| `tv2v:Task_195` | [Subject auto reframe](../pipelines/tasks/tv2v/Task_195/README.md) | Main | 10,990 |
| `tv2v:Task_23` | [Video outpainting](../pipelines/tasks/tv2v/Task_23/README.md) | Main | 179,615 |
| `tv2v:Task_276` | [Video scene text replacement](../pipelines/tasks/tv2v/Task_276/README.md) | Main | 330 |
| `tv2v:Task_325` | [Ditto local video editing](../pipelines/tasks/tv2v/Task_325/README.md) | Main | 369,381 |
| `tv2v:Task_349` | [Instruction guided region preserving video editing](../pipelines/tasks/tv2v/Task_349/README.md) | Transfer | 524,634 |
| `tv2v:Task_354` | [Instruction guided video editing](../pipelines/tasks/tv2v/Task_354/README.md) | Main | 1,019,570 |
| `tv2v:Task_359` | [Joint audio visual video editing](../pipelines/tasks/tv2v/Task_359/README.md) | Transfer | 9,050 |
| `tv2v:Task_381` | [Subject aware background bokeh editing](../pipelines/tasks/tv2v/Task_381/README.md) | Main | 928 |
| `tv2v:Task_402` | [Compositional multi instruction video editing](../pipelines/tasks/tv2v/Task_402/README.md) | Main | 102,649 |
| `tv2v:Task_428` | [Same time background and scenery replacement](../pipelines/tasks/tv2v/Task_428/README.md) | Main | 229 |
| `tv2v:Task_444` | [Text guided directional relighting](../pipelines/tasks/tv2v/Task_444/README.md) | Transfer | 62,185 |
| `tv2v:Task_445` | [Instruction guided weather editing](../pipelines/tasks/tv2v/Task_445/README.md) | Transfer | 49,233 |
| `tv2v:Task_446` | [Instruction guided season environment editing](../pipelines/tasks/tv2v/Task_446/README.md) | Main | 7,750 |
| `tv2v:Task_447` | [Instruction guided VFX editing](../pipelines/tasks/tv2v/Task_447/README.md) | Transfer | 605 |
| `tv2v:Task_458` | [Instruction-guided background replacement (OpenVE-HQ-1M)](../pipelines/tasks/tv2v/Task_458/README.md) | Transfer | 134,822 |
| `tv2v:Task_548` | [FineVideo RGB to grayscale video conversion](../pipelines/tasks/tv2v/Task_548/README.md) | Transfer | 76,757 |
| `tv2v:Task_570` | [Motion aware video exposure blur synthesis](../pipelines/tasks/tv2v/Task_570/README.md) | Transfer | 270 |
| `tv2v:Task_585` | [LAIA trajectory preserving clear to hard rain driving translation](../pipelines/tasks/tv2v/Task_585/README.md) | Main | 16,312 |
| `tv2v:Task_641` | [ANAKIN local appearance swap](../pipelines/tasks/tv2v/Task_641/README.md) | Transfer | 233 |
| `tv2v:Task_84` | [Shadow consistency moving light](../pipelines/tasks/tv2v/Task_84/README.md) | Transfer | 1,015 |

## Spatial Structure & Geometry

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_256` | [Lane topology annotation](../pipelines/tasks/rv2v/Task_256/README.md) | Main | 1,712 |
| `rv2v:Task_394` | [Synchronized stereo RGB to disparity visualization](../pipelines/tasks/rv2v/Task_394/README.md) | Main | 862 |
| `rv2v:Task_415` | [Event guided synchronized depth video reconstruction](../pipelines/tasks/rv2v/Task_415/README.md) | Transfer | 32 |
| `rv2v:Task_469` | [Reference initialized soccer team position minimap reconstruction](../pipelines/tasks/rv2v/Task_469/README.md) | Transfer | 13,211 |
| `rv2v:Task_589` | [Reference initialized dance footwork top view reconstruction](../pipelines/tasks/rv2v/Task_589/README.md) | Transfer | 14,415 |
| `rv2v:Task_672` | [AV2 multiview RGB and map to synchronized 3D scene BEV](../pipelines/tasks/rv2v/Task_672/README.md) | Transfer | 1,712 |
| `tv2v:Task_100` | [Camera ego motion trajectory visualization](../pipelines/tasks/tv2v/Task_100/README.md) | Transfer | 100 |
| `tv2v:Task_145` | [Indoor 3D object box visualization](../pipelines/tasks/tv2v/Task_145/README.md) | Transfer | 9,988 |
| `tv2v:Task_171` | [Human skeleton annotation](../pipelines/tasks/tv2v/Task_171/README.md) | Main | 77,495 |
| `tv2v:Task_184` | [SLAM loop closure detection](../pipelines/tasks/tv2v/Task_184/README.md) | Main | 1,000 |
| `tv2v:Task_243` | [Walkthrough to floorplan reconstruction](../pipelines/tasks/tv2v/Task_243/README.md) | Transfer | 3,500 |
| `tv2v:Task_254` | [Depth map video rendering](../pipelines/tasks/tv2v/Task_254/README.md) | Main | 42,383 |
| `tv2v:Task_263` | [Prompt guided single object 3D grounding](../pipelines/tasks/tv2v/Task_263/README.md) | Main | 1,044 |
| `tv2v:Task_305` | [Camera egomotion trajectory visualization](../pipelines/tasks/tv2v/Task_305/README.md) | Transfer | 1,122 |
| `tv2v:Task_315` | [Egocentric amodal object pose continuity visualization](../pipelines/tasks/tv2v/Task_315/README.md) | Main | 526 |
| `tv2v:Task_317` | [RGB video to publisher relative depth](../pipelines/tasks/tv2v/Task_317/README.md) | Main | 327,528 |
| `tv2v:Task_34` | [Motion transfer](../pipelines/tasks/tv2v/Task_34/README.md) | Main | 3,386 |
| `tv2v:Task_347` | [Temporal road structure BEV reconstruction](../pipelines/tasks/tv2v/Task_347/README.md) | Main | 1,140 |
| `tv2v:Task_366` | [Frame aligned bimanual hand skeleton overlay](../pipelines/tasks/tv2v/Task_366/README.md) | Transfer | 81,802 |
| `tv2v:Task_372` | [TartanGround front RGB to fixed scale depth colormap](../pipelines/tasks/tv2v/Task_372/README.md) | Main | 14,792 |
| `tv2v:Task_396` | [Multiview RGB to LiDAR range video](../pipelines/tasks/tv2v/Task_396/README.md) | Transfer | 10,000 |
| `tv2v:Task_403` | [Dynamic camera intrinsics depth video visualization](../pipelines/tasks/tv2v/Task_403/README.md) | Transfer | 818 |
| `tv2v:Task_414` | [Event camera object 6D pose mask overlay visualization](../pipelines/tasks/tv2v/Task_414/README.md) | Main | 3,948 |
| `tv2v:Task_433` | [Identity aware soccer game state minimap reconstruction](../pipelines/tasks/tv2v/Task_433/README.md) | Transfer | 16,275 |
| `tv2v:Task_468` | [Soccer pitch marking semantic video reconstruction](../pipelines/tasks/tv2v/Task_468/README.md) | Transfer | 9,091 |
| `tv2v:Task_47` | [Depth estimation](../pipelines/tasks/tv2v/Task_47/README.md) | Main | 5,640 |
| `tv2v:Task_502` | [TartanAir depth heatmap overlay editing](../pipelines/tasks/tv2v/Task_502/README.md) | Main | 4,350 |
| `tv2v:Task_507` | [Monocular video to 3D human mesh recovery](../pipelines/tasks/tv2v/Task_507/README.md) | Main | 9,930 |
| `tv2v:Task_521` | [Synthetic physics RGB to metric depth video](../pipelines/tasks/tv2v/Task_521/README.md) | Transfer | 14,834 |
| `tv2v:Task_538` | [Stereo RGB to metric depth video](../pipelines/tasks/tv2v/Task_538/README.md) | Transfer | 14,826 |
| `tv2v:Task_549` | [Pedestrian pose depth occlusion visualization](../pipelines/tasks/tv2v/Task_549/README.md) | Main | 16,808 |
| `tv2v:Task_577` | [Wild-SDG synthetic RGB to publisher depth pseudolabel video](../pipelines/tasks/tv2v/Task_577/README.md) | Main | 952,089 |
| `tv2v:Task_578` | [Synthetic human RGB to publisher 2D pose projection overlay](../pipelines/tasks/tv2v/Task_578/README.md) | Main | 49,862 |
| `tv2v:Task_580` | [Robot RGB to publisher depth video](../pipelines/tasks/tv2v/Task_580/README.md) | Main | 35,819 |
| `tv2v:Task_618` | [Calibrated product metric dimension visualization](../pipelines/tasks/tv2v/Task_618/README.md) | Transfer | 1,024 |
| `tv2v:Task_630` | [AV2 RGB to dynamic LiDAR geometry](../pipelines/tasks/tv2v/Task_630/README.md) | Main | 17,832 |
| `tv2v:Task_654` | [GPS coordinate conditioned rotating globe marking](../pipelines/tasks/tv2v/Task_654/README.md) | Transfer | 32,850 |
| `tv2v:Task_670` | [Textured animation to skeletal motion visualization](../pipelines/tasks/tv2v/Task_670/README.md) | Main | 8,285 |
| `tv2v:Task_742` | [Synthetic RGB to metric depth video](../pipelines/tasks/tv2v/Task_742/README.md) | Transfer | 8,493 |
| `tv2v:Task_743` | [Basketball pose track visualization](../pipelines/tasks/tv2v/Task_743/README.md) | Transfer | 1,855 |

## Identity, Motion & Interaction

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_300` | [VISOR egocentric entity mask and label overlay](../pipelines/tasks/rv2v/Task_300/README.md) | Transfer | 28,414 |
| `rv2v:Task_322` | [Reference conditioned physical point tracking](../pipelines/tasks/rv2v/Task_322/README.md) | Main | 2,145 |
| `rv2v:Task_328` | [Bimanual manipulation process panel](../pipelines/tasks/rv2v/Task_328/README.md) | Transfer | 70,720 |
| `rv2v:Task_364` | [Aerial vehicle trajectory overlay](../pipelines/tasks/rv2v/Task_364/README.md) | Transfer | 984 |
| `rv2v:Task_384` | [Robot touch contact onset visualization](../pipelines/tasks/rv2v/Task_384/README.md) | Transfer | 8,883 |
| `rv2v:Task_492` | [Synthetic RGB to long term point track visualization](../pipelines/tasks/rv2v/Task_492/README.md) | Transfer | 8 |
| `rv2v:Task_530` | [Query cell descendant lineage tracking video](../pipelines/tasks/rv2v/Task_530/README.md) | Main | 29,261 |
| `rv2v:Task_575` | [VIPSeg temporally consistent video panoptic segmentation](../pipelines/tasks/rv2v/Task_575/README.md) | Transfer | 3,137 |
| `rv2v:Task_579` | [RGB with first frame object reference to publisher mask overlay](../pipelines/tasks/rv2v/Task_579/README.md) | Main | 41,727 |
| `tv2v:Task_10` | [Sports analysis](../pipelines/tasks/tv2v/Task_10/README.md) | Main | 856 |
| `tv2v:Task_108` | [Pedestrian future position edit](../pipelines/tasks/tv2v/Task_108/README.md) | Transfer | 392 |
| `tv2v:Task_120` | [Dense optical flow visualization](../pipelines/tasks/tv2v/Task_120/README.md) | Transfer | 46 |
| `tv2v:Task_14` | [Ball tracking](../pipelines/tasks/tv2v/Task_14/README.md) | Main | 185 |
| `tv2v:Task_144` | [Video instance identity tracking](../pipelines/tasks/tv2v/Task_144/README.md) | Main | 3,149 |
| `tv2v:Task_150` | [Language grounded target tracking](../pipelines/tasks/tv2v/Task_150/README.md) | Main | 36,891 |
| `tv2v:Task_156` | [Motion expression referring segmentation](../pipelines/tasks/tv2v/Task_156/README.md) | Main | 24,593 |
| `tv2v:Task_181` | [Category instance counting](../pipelines/tasks/tv2v/Task_181/README.md) | Main | 3,906 |
| `tv2v:Task_182` | [First frame guided single object video segmentation](../pipelines/tasks/tv2v/Task_182/README.md) | Main | 8,427 |
| `tv2v:Task_20` | [Crowd flow direction](../pipelines/tasks/tv2v/Task_20/README.md) | Main | 497 |
| `tv2v:Task_221` | [Rigid body 3D velocity visualization](../pipelines/tasks/tv2v/Task_221/README.md) | Transfer | 58,803 |
| `tv2v:Task_248` | [Category conditioned multi object tracking](../pipelines/tasks/tv2v/Task_248/README.md) | Main | 1,552 |
| `tv2v:Task_252` | [Vehicle motion state annotation](../pipelines/tasks/tv2v/Task_252/README.md) | Main | 1,000 |
| `tv2v:Task_255` | [Vehicle motion state annotation](../pipelines/tasks/tv2v/Task_255/README.md) | Main | 850 |
| `tv2v:Task_271` | [Visual prompt mask propagation](../pipelines/tasks/tv2v/Task_271/README.md) | Main | 3,337 |
| `tv2v:Task_291` | [Face tracking overlay](../pipelines/tasks/tv2v/Task_291/README.md) | Main | 19,964 |
| `tv2v:Task_297` | [Gaze primed hand object interaction phase visualization](../pipelines/tasks/tv2v/Task_297/README.md) | Main | 8,334 |
| `tv2v:Task_307` | [Point trajectory tracking visualization](../pipelines/tasks/tv2v/Task_307/README.md) | Main | 10,000 |
| `tv2v:Task_309` | [Video object relation annotation](../pipelines/tasks/tv2v/Task_309/README.md) | Main | 4,802 |
| `tv2v:Task_313` | [Tool mediated contact topology state visualization](../pipelines/tasks/tv2v/Task_313/README.md) | Transfer | 3,030 |
| `tv2v:Task_314` | [Multi object bin custody and occupancy visualization](../pipelines/tasks/tv2v/Task_314/README.md) | Main | 8,871 |
| `tv2v:Task_316` | [Bimanual object mesh contact state visualization](../pipelines/tasks/tv2v/Task_316/README.md) | Main | 710 |
| `tv2v:Task_336` | [Mask-guided video object segmentation](../pipelines/tasks/tv2v/Task_336/README.md) | Main | 4,797 |
| `tv2v:Task_348` | [Driving actor motion state trajectory annotation](../pipelines/tasks/tv2v/Task_348/README.md) | Transfer | 1,339 |
| `tv2v:Task_351` | [Physion object relative velocity visualization](../pipelines/tasks/tv2v/Task_351/README.md) | Transfer | 19,907 |
| `tv2v:Task_352` | [Support relation loss falling onset annotation](../pipelines/tasks/tv2v/Task_352/README.md) | Main | 1,666 |
| `tv2v:Task_367` | [Multi person identity and trajectory visualization](../pipelines/tasks/tv2v/Task_367/README.md) | Transfer | 11,456 |
| `tv2v:Task_370` | [Pedestrian scale transition timeline](../pipelines/tasks/tv2v/Task_370/README.md) | Transfer | 10,966 |
| `tv2v:Task_374` | [Temporal disocclusion region visualization](../pipelines/tasks/tv2v/Task_374/README.md) | Main | 10,000 |
| `tv2v:Task_411` | [Temporal road text spotting tracking and transcription visualization](../pipelines/tasks/tv2v/Task_411/README.md) | Transfer | 4,989 |
| `tv2v:Task_423` | [Humanoid foot contact slip visualization](../pipelines/tasks/tv2v/Task_423/README.md) | Main | 7,717 |
| `tv2v:Task_491` | [Visible object instance segmentation video](../pipelines/tasks/tv2v/Task_491/README.md) | Transfer | 9,669 |
| `tv2v:Task_505` | [Collision event causal annotation](../pipelines/tasks/tv2v/Task_505/README.md) | Main | 13,659 |
| `tv2v:Task_533` | [Digital typhoon intensity track visualization](../pipelines/tasks/tv2v/Task_533/README.md) | Transfer | 10,232 |
| `tv2v:Task_556` | [Wildlife instance mask tracking visualization](../pipelines/tasks/tv2v/Task_556/README.md) | Transfer | 11,607 |
| `tv2v:Task_557` | [Camouflaged animal bounding-box motion state visualization](../pipelines/tasks/tv2v/Task_557/README.md) | Main | 141 |
| `tv2v:Task_574` | [Virtual KITTI 2 monocular world motion magnitude heatmap](../pipelines/tasks/tv2v/Task_574/README.md) | Transfer | 199 |
| `tv2v:Task_629` | [AV2 actor motion state visualization](../pipelines/tasks/tv2v/Task_629/README.md) | Transfer | 15,119 |
| `tv2v:Task_639` | [First frame query point trajectory visualization](../pipelines/tasks/tv2v/Task_639/README.md) | Main | 1,728 |
| `tv2v:Task_660` | [Human motion trail overlay video](../pipelines/tasks/tv2v/Task_660/README.md) | Transfer | 3,000 |
| `tv2v:Task_668` | [PhysInOne RGB instance mask overlay](../pipelines/tasks/tv2v/Task_668/README.md) | Transfer | 11,164 |
| `tv2v:Task_715` | [Object transformation identity segmentation](../pipelines/tasks/tv2v/Task_715/README.md) | Transfer | 765 |

## Semantic Perception & Understanding

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_375` | [Prompt conditioned robot subgoal progress visualization](../pipelines/tasks/rv2v/Task_375/README.md) | Main | 149,398 |
| `rv2v:Task_383` | [Language robot video matching visualization](../pipelines/tasks/rv2v/Task_383/README.md) | Transfer | 39,976 |
| `rv2v:Task_389` | [Multi person keyframe action snapshot visualization](../pipelines/tasks/rv2v/Task_389/README.md) | Transfer | 2,500 |
| `rv2v:Task_410` | [Yeast budding state visualization](../pipelines/tasks/rv2v/Task_410/README.md) | Transfer | 5,000 |
| `rv2v:Task_439` | [Reference guided liquid pouring overflow status visualization](../pipelines/tasks/rv2v/Task_439/README.md) | Transfer | 594 |
| `rv2v:Task_527` | [Wetland bird species localization visualization](../pipelines/tasks/rv2v/Task_527/README.md) | Transfer | 1,395 |
| `rv2v:Task_616` | [Echocardiography cardiac cycle function visualization](../pipelines/tasks/rv2v/Task_616/README.md) | Transfer | 9,888 |
| `tv2v:Task_1` | [Medical segmentation](../pipelines/tasks/tv2v/Task_1/README.md) | Main | 36,053 |
| `tv2v:Task_115` | [Video semantic segmentation](../pipelines/tasks/tv2v/Task_115/README.md) | Main | 2,495 |
| `tv2v:Task_133` | [Video saliency gaze prediction](../pipelines/tasks/tv2v/Task_133/README.md) | Main | 7,540 |
| `tv2v:Task_146` | [Video action boundary visualization](../pipelines/tasks/tv2v/Task_146/README.md) | Transfer | 1,000 |
| `tv2v:Task_157` | [Hand object interaction segmentation](../pipelines/tasks/tv2v/Task_157/README.md) | Main | 4,204 |
| `tv2v:Task_163` | [Temporal video alpha matting](../pipelines/tasks/tv2v/Task_163/README.md) | Main | 7,274 |
| `tv2v:Task_239` | [Document layout role visualization](../pipelines/tasks/tv2v/Task_239/README.md) | Main | 1,200 |
| `tv2v:Task_244` | [Face manipulation region localization](../pipelines/tasks/tv2v/Task_244/README.md) | Transfer | 3,999 |
| `tv2v:Task_246` | [Surface material property visualization](../pipelines/tasks/tv2v/Task_246/README.md) | Transfer | 19,208 |
| `tv2v:Task_264` | [Robot masked action visualization](../pipelines/tasks/tv2v/Task_264/README.md) | Main | 3,484 |
| `tv2v:Task_282` | [Action prediction overlay](../pipelines/tasks/tv2v/Task_282/README.md) | Transfer | 76,545 |
| `tv2v:Task_308` | [Repetitive action counting annotation](../pipelines/tasks/tv2v/Task_308/README.md) | Main | 1,035 |
| `tv2v:Task_331` | [Robot tool target semantic role highlighting](../pipelines/tasks/tv2v/Task_331/README.md) | Main | 1,207 |
| `tv2v:Task_338` | [Industrial smoke emission status visualization](../pipelines/tasks/tv2v/Task_338/README.md) | Transfer | 12,514 |
| `tv2v:Task_345` | [ActivityNet caption guided event clip extraction](../pipelines/tasks/tv2v/Task_345/README.md) | Transfer | 16,709 |
| `tv2v:Task_350` | [Road traffic control facility mask and label overlay](../pipelines/tasks/tv2v/Task_350/README.md) | Transfer | 530 |
| `tv2v:Task_353` | [Domino chain trigger order reconstruction](../pipelines/tasks/tv2v/Task_353/README.md) | Main | 2,834 |
| `tv2v:Task_360` | [Satellite building lifecycle tracking](../pipelines/tasks/tv2v/Task_360/README.md) | Transfer | 704 |
| `tv2v:Task_365` | [Clip action recognition overlay](../pipelines/tasks/tv2v/Task_365/README.md) | Transfer | 193,686 |
| `tv2v:Task_380` | [Dyadic mouse social behavior role visualization](../pipelines/tasks/tv2v/Task_380/README.md) | Main | 5,679 |
| `tv2v:Task_395` | [Robust moving foreground segmentation](../pipelines/tasks/tv2v/Task_395/README.md) | Main | 1,092 |
| `tv2v:Task_399` | [Shot transition boundary annotation video generation](../pipelines/tasks/tv2v/Task_399/README.md) | Transfer | 10,000 |
| `tv2v:Task_431` | [Egocentric gaze scanpath state reconstruction](../pipelines/tasks/tv2v/Task_431/README.md) | Main | 783 |
| `tv2v:Task_461` | [Video question answering with an answer panel (FUNQA)](../pipelines/tasks/tv2v/Task_461/README.md) | Transfer | 4 |
| `tv2v:Task_471` | [Moving cable motion segmentation](../pipelines/tasks/tv2v/Task_471/README.md) | Main | 312 |
| `tv2v:Task_490` | [Industrial procedure keystep timeline overlay](../pipelines/tasks/tv2v/Task_490/README.md) | Transfer | 307 |
| `tv2v:Task_504` | [Accident driver attention prediction](../pipelines/tasks/tv2v/Task_504/README.md) | Main | 1,278 |
| `tv2v:Task_545` | [Multi person sports phase coordination visualization](../pipelines/tasks/tv2v/Task_545/README.md) | Transfer | 5,000 |
| `tv2v:Task_552` | [Street scene city option selection](../pipelines/tasks/tv2v/Task_552/README.md) | Transfer | 6,695 |
| `tv2v:Task_566` | [Automatic descriptive caption overlay](../pipelines/tasks/tv2v/Task_566/README.md) | Transfer | 16,625 |
| `tv2v:Task_6` | [Autonomous driving object recognition](../pipelines/tasks/tv2v/Task_6/README.md) | Main | 11,445 |
| `tv2v:Task_619` | [CAD primitive type visualization](../pipelines/tasks/tv2v/Task_619/README.md) | Transfer | 9,804,899 |
| `tv2v:Task_633` | [Desktop GUI action event visualization](../pipelines/tasks/tv2v/Task_633/README.md) | Transfer | 5,402 |
| `tv2v:Task_647` | [Road pothole binary mask video segmentation](../pipelines/tasks/tv2v/Task_647/README.md) | Main | 619 |
| `tv2v:Task_669` | [DarkAct thermal action label panel](../pipelines/tasks/tv2v/Task_669/README.md) | Transfer | 8,769 |

## Constraint Reasoning, Assessment & Correction

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_241` | [Classical algorithm execution trace visualization](../pipelines/tasks/rv2v/Task_241/README.md) | Transfer | 29,582 |
| `rv2v:Task_337` | [Robot demonstration completion quality visualization](../pipelines/tasks/rv2v/Task_337/README.md) | Transfer | 5,113 |
| `rv2v:Task_339` | [Reference guided robot cycle timing normalization](../pipelines/tasks/rv2v/Task_339/README.md) | Main | 11,556 |
| `rv2v:Task_341` | [Robot command state tracking error visualization](../pipelines/tasks/rv2v/Task_341/README.md) | Transfer | 53,930 |
| `rv2v:Task_452` | [Reference guided analogical chess puzzle solving](../pipelines/tasks/rv2v/Task_452/README.md) | Main | 100,000 |
| `tv2v:S-269` | [Temporal rewrite](../pipelines/tasks/tv2v/S-269/README.md) | Main | 17,037 |
| `tv2v:Task_19` | [OOPS! reverse video](../pipelines/tasks/tv2v/Task_19/README.md) | Transfer | 6 |
| `tv2v:Task_194` | [Tracking error correction](../pipelines/tasks/tv2v/Task_194/README.md) | Main | 13,819 |
| `tv2v:Task_240` | [Scientific plot reasoning visualization](../pipelines/tasks/tv2v/Task_240/README.md) | Transfer | 90,309 |
| `tv2v:Task_245` | [Fluid vorticity field visualization](../pipelines/tasks/tv2v/Task_245/README.md) | Transfer | 10,368 |
| `tv2v:Task_247` | [Chip power map to IR drop visualization](../pipelines/tasks/tv2v/Task_247/README.md) | Transfer | 8 |
| `tv2v:Task_285` | [Segmentation mask correction](../pipelines/tasks/tv2v/Task_285/README.md) | Main | 50,583 |
| `tv2v:Task_289` | [Assembly mistake detection annotation](../pipelines/tasks/tv2v/Task_289/README.md) | Transfer | 29,134 |
| `tv2v:Task_306` | [Laser reflection path prediction](../pipelines/tasks/tv2v/Task_306/README.md) | Main | 10,000 |
| `tv2v:Task_31` | [Causal completion](../pipelines/tasks/tv2v/Task_31/README.md) | Main | 10,455 |
| `tv2v:Task_311` | [Causal video question answer visualization](../pipelines/tasks/tv2v/Task_311/README.md) | Transfer | 10,321 |
| `tv2v:Task_327` | [Video delighting and material recovery](../pipelines/tasks/tv2v/Task_327/README.md) | Main | 1,470 |
| `tv2v:Task_329` | [Sliding friction coefficient visualization](../pipelines/tasks/tv2v/Task_329/README.md) | Transfer | 10,638 |
| `tv2v:Task_33` | [Vector narrative reordering](../pipelines/tasks/tv2v/Task_33/README.md) | Transfer | 4,800 |
| `tv2v:Task_398` | [Perceptual video quality score visualization](../pipelines/tasks/tv2v/Task_398/README.md) | Transfer | 10,000 |
| `tv2v:Task_406` | [Paper folding punch unfolding](../pipelines/tasks/tv2v/Task_406/README.md) | Main | 10,000 |
| `tv2v:Task_407` | [Circuit connectivity reasoning](../pipelines/tasks/tv2v/Task_407/README.md) | Main | 10,000 |
| `tv2v:Task_440` | [Deformable object strain visualization](../pipelines/tasks/tv2v/Task_440/README.md) | Main | 4,096 |
| `tv2v:Task_457` | [CLEVRER counterfactual event visualization](../pipelines/tasks/tv2v/Task_457/README.md) | Main | 15,000 |
| `tv2v:Task_474` | [Stereo pair temporal desynchronization correction](../pipelines/tasks/tv2v/Task_474/README.md) | Transfer | 10,000 |
| `tv2v:Task_48` | [Rehabilitation action assessment](../pipelines/tasks/tv2v/Task_48/README.md) | Main | 483 |
| `tv2v:Task_487` | [Workout form error annotation](../pipelines/tasks/tv2v/Task_487/README.md) | Transfer | 3,875 |
| `tv2v:Task_506` | [Traffic event causal QA visualization](../pipelines/tasks/tv2v/Task_506/README.md) | Transfer | 13 |
| `tv2v:Task_565` | [Reverse stroke order redrawing](../pipelines/tasks/tv2v/Task_565/README.md) | Transfer | 1,000,000 |
| `tv2v:Task_595` | [Manim instruction conditioned animation continuation](../pipelines/tasks/tv2v/Task_595/README.md) | Transfer | 987 |
| `tv2v:Task_617` | [Prompt conditioned analog clock time shift](../pipelines/tasks/tv2v/Task_617/README.md) | Main | 1,440 |
| `tv2v:Task_644` | [RGB to diffuse albedo video](../pipelines/tasks/tv2v/Task_644/README.md) | Transfer | 540 |
| `tv2v:Task_662` | [Contact response timing repair](../pipelines/tasks/tv2v/Task_662/README.md) | Main | 1,024 |
| `tv2v:Task_673` | [DROID local temporal corruption restoration](../pipelines/tasks/tv2v/Task_673/README.md) | Main | 548 |
| `tv2v:Task_674` | [Robot manipulation local temporal corruption restoration](../pipelines/tasks/tv2v/Task_674/README.md) | Main | 1,562,797 |

## Visual Restoration & Completion

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_301` | [Multi camera reference guided video super resolution](../pipelines/tasks/rv2v/Task_301/README.md) | Transfer | 206 |
| `rv2v:Task_303` | [Industrial egocentric temporal gap repair with exocentric video reference](../pipelines/tasks/rv2v/Task_303/README.md) | Main | 23 |
| `rv2v:Task_592` | [Reference guided UCF101 video colorization](../pipelines/tasks/rv2v/Task_592/README.md) | Transfer | 12,344 |
| `rv2v:Task_698` | [Reference-guided video colorization](../pipelines/tasks/rv2v/Task_698/README.md) | Main | 898,556 |
| `tv2v:Task_105` | [Video harmonization](../pipelines/tasks/tv2v/Task_105/README.md) | Main | 3,194 |
| `tv2v:Task_117` | [Fisheye video rectification](../pipelines/tasks/tv2v/Task_117/README.md) | Main | 5,558 |
| `tv2v:Task_119` | [Rolling-shutter correction](../pipelines/tasks/tv2v/Task_119/README.md) | Transfer | 1,831 |
| `tv2v:Task_121` | [Indoor video dehazing](../pipelines/tasks/tv2v/Task_121/README.md) | Main | 48 |
| `tv2v:Task_130` | [Video motion deblurring](../pipelines/tasks/tv2v/Task_130/README.md) | Main | 333 |
| `tv2v:Task_132` | [Outdoor video dehazing](../pipelines/tasks/tv2v/Task_132/README.md) | Main | 2,924 |
| `tv2v:Task_134` | [Video frame interpolation](../pipelines/tasks/tv2v/Task_134/README.md) | Transfer | 4,408 |
| `tv2v:Task_135` | [Low light video enhancement](../pipelines/tasks/tv2v/Task_135/README.md) | Main | 390 |
| `tv2v:Task_162` | [Video compression artifact removal](../pipelines/tasks/tv2v/Task_162/README.md) | Transfer | 810 |
| `tv2v:Task_164` | [Screen video moire removal](../pipelines/tasks/tv2v/Task_164/README.md) | Main | 1,160 |
| `tv2v:Task_196` | [Video deinterlacing artifact removal](../pipelines/tasks/tv2v/Task_196/README.md) | Transfer | 66,120 |
| `tv2v:Task_197` | [Temporal auto white balance pumping correction](../pipelines/tasks/tv2v/Task_197/README.md) | Main | 10,278 |
| `tv2v:Task_198` | [Dashcam video super resolution](../pipelines/tasks/tv2v/Task_198/README.md) | Main | 43,806 |
| `tv2v:Task_199` | [Dashcam video compression artifact removal](../pipelines/tasks/tv2v/Task_199/README.md) | Main | 43,806 |
| `tv2v:Task_238` | [Doodle stroke order reconstruction](../pipelines/tasks/tv2v/Task_238/README.md) | Main | 1,200 |
| `tv2v:Task_266` | [Analog head switching noise correction](../pipelines/tasks/tv2v/Task_266/README.md) | Main | 9,654 |
| `tv2v:Task_278` | [Action-conditioned gameplay stutter repair](../pipelines/tasks/tv2v/Task_278/README.md) | Main | 119,045 |
| `tv2v:Task_296` | [Sparse frame dance motion restoration](../pipelines/tasks/tv2v/Task_296/README.md) | Main | 99,937 |
| `tv2v:Task_318` | [Clean reference guided video lens flare removal](../pipelines/tasks/tv2v/Task_318/README.md) | Main | 1,073 |
| `tv2v:Task_335` | [Tone mapped HDR to rich color short exposure rendering](../pipelines/tasks/tv2v/Task_335/README.md) | Main | 1,000 |
| `tv2v:Task_342` | [Atmospheric turbulence restoration](../pipelines/tasks/tv2v/Task_342/README.md) | Main | 23,720 |
| `tv2v:Task_357` | [Blind bitstream corrupted video recovery](../pipelines/tasks/tv2v/Task_357/README.md) | Main | 29,192 |
| `tv2v:Task_378` | [Bounded compression degradation video restoration](../pipelines/tasks/tv2v/Task_378/README.md) | Main | 11,524 |
| `tv2v:Task_379` | [SAR guided multitemporal satellite cloud removal](../pipelines/tasks/tv2v/Task_379/README.md) | Transfer | 3,714 |
| `tv2v:Task_405` | [Temporally consistent rain restoration](../pipelines/tasks/tv2v/Task_405/README.md) | Transfer | 1,000 |
| `tv2v:Task_424` | [Dynamic snow video removal](../pipelines/tasks/tv2v/Task_424/README.md) | Main | 76 |
| `tv2v:Task_441` | [Periodic flicker banding removal](../pipelines/tasks/tv2v/Task_441/README.md) | Transfer | 1,011 |
| `tv2v:Task_484` | [Accelerated cardiac cine MRI reconstruction](../pipelines/tasks/tv2v/Task_484/README.md) | Main | 837 |
| `tv2v:Task_510` | [Foreign frame intrusion repair](../pipelines/tasks/tv2v/Task_510/README.md) | Transfer | 6 |
| `tv2v:Task_535` | [Laparoscopic surgical smoke removal](../pipelines/tasks/tv2v/Task_535/README.md) | Main | 120 |
| `tv2v:Task_536` | [Ultrasound sparse array video reconstruction](../pipelines/tasks/tv2v/Task_536/README.md) | Transfer | 23 |
| `tv2v:Task_540` | [Composite video dot crawl removal](../pipelines/tasks/tv2v/Task_540/README.md) | Transfer | 8 |
| `tv2v:Task_541` | [Analog scanline dropout repair](../pipelines/tasks/tv2v/Task_541/README.md) | Transfer | 10,000 |
| `tv2v:Task_544` | [Uncropped full frame video stabilization](../pipelines/tasks/tv2v/Task_544/README.md) | Transfer | 1,303 |
| `tv2v:Task_558` | [Mobile document video perspective rectification](../pipelines/tasks/tv2v/Task_558/README.md) | Transfer | 500 |
| `tv2v:Task_615` | [Video gamma transfer mismatch correction](../pipelines/tasks/tv2v/Task_615/README.md) | Main | 6,000 |
| `tv2v:Task_64` | [Object permanence repair](../pipelines/tasks/tv2v/Task_64/README.md) | Main | 1,465 |
| `tv2v:Task_656` | [Radial chromatic aberration correction](../pipelines/tasks/tv2v/Task_656/README.md) | Main | 847 |
| `tv2v:Task_657` | [Temporal frame echo removal](../pipelines/tasks/tv2v/Task_657/README.md) | Transfer | 350 |
| `tv2v:Task_658` | [Temporal focus breathing correction](../pipelines/tasks/tv2v/Task_658/README.md) | Transfer | 3,200 |
| `tv2v:Task_663` | [Robot trajectory gap completion](../pipelines/tasks/tv2v/Task_663/README.md) | Main | 9,525 |
| `tv2v:Task_70` | [Video stabilization](../pipelines/tasks/tv2v/Task_70/README.md) | Main | 1,303 |
| `tv2v:Task_712` | [PVDD dynamic scene video denoising](../pipelines/tasks/tv2v/Task_712/README.md) | Transfer | 558 |
| `tv2v:Task_738` | [Compressed text video restoration](../pipelines/tasks/tv2v/Task_738/README.md) | Transfer | 992 |
| `tv2v:Task_9` | [Old film restoration](../pipelines/tasks/tv2v/Task_9/README.md) | Main | 9,174 |
| `tv2v:Task_91` | [Sparse frame motion restoration](../pipelines/tasks/tv2v/Task_91/README.md) | Main | 67,442 |

## View Synthesis & Transformation

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_24` | [Reference guided bimanual robot exo to head ego translation](../pipelines/tasks/rv2v/Task_24/README.md) | Main | 8,951 |
| `rv2v:Task_251` | [Real robot cross view translation](../pipelines/tasks/rv2v/Task_251/README.md) | Main | 90,517 |
| `rv2v:Task_290` | [Camera conditioned novel view video rerendering](../pipelines/tasks/rv2v/Task_290/README.md) | Transfer | 30,600 |
| `rv2v:Task_413` | [External to eye in hand video translation](../pipelines/tasks/rv2v/Task_413/README.md) | Main | 4,213 |
| `rv2v:Task_422` | [Reference guided cross wrist garment manipulation view translation](../pipelines/tasks/rv2v/Task_422/README.md) | Main | 2,000 |
| `rv2v:Task_494` | [Robot multiview reproduction](../pipelines/tasks/rv2v/Task_494/README.md) | Main | 1,567,038 |
| `rv2v:Task_563` | [Reference guided camera motion transfer](../pipelines/tasks/rv2v/Task_563/README.md) | Transfer | 1,154,791 |
| `rv2v:Task_590` | [Reference guided DexYCB grasp cross view translation](../pipelines/tasks/rv2v/Task_590/README.md) | Transfer | 56,000 |
| `tv2v:Task_13` | [Novel view generation](../pipelines/tasks/tv2v/Task_13/README.md) | Main | 8,916 |
| `tv2v:Task_16` | [Scene novel view generation](../pipelines/tasks/tv2v/Task_16/README.md) | Main | 6,772 |
| `tv2v:Task_250` | [Reassemble cross view translation](../pipelines/tasks/tv2v/Task_250/README.md) | Transfer | 11,717 |
| `tv2v:Task_251` | [Real robot cross view translation](../pipelines/tasks/tv2v/Task_251/README.md) | Transfer | 90,517 |
| `tv2v:Task_334` | [Prompt guided single view multishot recinematography](../pipelines/tasks/tv2v/Task_334/README.md) | Main | 3,410 |
| `tv2v:Task_373` | [Synchronized multiview pinhole to robot fisheye video synthesis](../pipelines/tasks/tv2v/Task_373/README.md) | Main | 1,392,409 |
| `tv2v:Task_421` | [Synchronized top to wrist garment manipulation view translation](../pipelines/tasks/tv2v/Task_421/README.md) | Main | 2,000 |
| `tv2v:Task_435` | [Partial multiview to hidden camera reconstruction](../pipelines/tasks/tv2v/Task_435/README.md) | Transfer | 49,244 |
| `tv2v:Task_450` | [Objaverse upper hemisphere to full sphere orbit completion](../pipelines/tasks/tv2v/Task_450/README.md) | Transfer | 18,346 |
| `tv2v:Task_531` | [Synchronized hand object novel view video generation](../pipelines/tasks/tv2v/Task_531/README.md) | Main | 3,687 |
| `tv2v:Task_584` | [Frontal ASL to temporally aligned side view](../pipelines/tasks/tv2v/Task_584/README.md) | Transfer | 1,109 |
| `tv2v:Task_62` | [Video depth enhancement](../pipelines/tasks/tv2v/Task_62/README.md) | Main | 1,715 |

## Cross-modal & Representation Translation

| Task | Implementation | Split | Data samples |
| --- | --- | --- | ---: |
| `rv2v:Task_261` | [Masked visual action conditioned video generation](../pipelines/tasks/rv2v/Task_261/README.md) | Main | 3,484 |
| `rv2v:Task_277` | [Event guided RGB video continuation](../pipelines/tasks/rv2v/Task_277/README.md) | Main | 1,673 |
| `rv2v:Task_283` | [Robot skeleton action visualization](../pipelines/tasks/rv2v/Task_283/README.md) | Main | 3,874 |
| `rv2v:Task_284` | [Robot EEF action visualization](../pipelines/tasks/rv2v/Task_284/README.md) | Main | 8,953 |
| `rv2v:Task_356` | [Action genome dynamic human object relation visualization](../pipelines/tasks/rv2v/Task_356/README.md) | Transfer | 9,570 |
| `rv2v:Task_497` | [Appearance reference guided skeletal animation](../pipelines/tasks/rv2v/Task_497/README.md) | Transfer | 20,764 |
| `rv2v:Task_537` | [Semantic depth to RGB video synthesis](../pipelines/tasks/rv2v/Task_537/README.md) | Transfer | 500 |
| `rv2v:Task_88` | [Radar echo and initial sky to ground sky](../pipelines/tasks/rv2v/Task_88/README.md) | Transfer | 12,222 |
| `tv2v:Task_22` | [Speech to sign](../pipelines/tasks/tv2v/Task_22/README.md) | Transfer | 16,316 |
| `tv2v:Task_222` | [Vision to tactile video prediction](../pipelines/tasks/tv2v/Task_222/README.md) | Transfer | 9,766 |
| `tv2v:Task_355` | [Reference guided isolated sign word caption overlay](../pipelines/tasks/tv2v/Task_355/README.md) | Main | 3,000 |
| `tv2v:Task_36` | [Thermal video](../pipelines/tasks/tv2v/Task_36/README.md) | Main | 1,665 |
| `tv2v:Task_376` | [ERA5 500 hPa geopotential to 2 m temperature translation](../pipelines/tasks/tv2v/Task_376/README.md) | Main | 5,752 |
| `tv2v:Task_377` | [Dual-gripper opening trace visualization](../pipelines/tasks/tv2v/Task_377/README.md) | Transfer | 479,592 |
| `tv2v:Task_397` | [FacePulse trace](../pipelines/tasks/tv2v/Task_397/README.md) | Transfer | 3,600 |
| `tv2v:Task_412` | [Grid visual lipreading to word timed subtitle video](../pipelines/tasks/tv2v/Task_412/README.md) | Transfer | 33,000 |
| `tv2v:Task_417` | [Visible wrist gripper opening state overlay](../pipelines/tasks/tv2v/Task_417/README.md) | Transfer | 5,628 |
| `tv2v:Task_418` | [Daytime visible to clean longwave infrared translation](../pipelines/tasks/tv2v/Task_418/README.md) | Main | 1,951 |
| `tv2v:Task_420` | [RGB to event camera motion translation](../pipelines/tasks/tv2v/Task_420/README.md) | Main | 1,207 |
| `tv2v:Task_425` | [Thermal to visible RGB video translation](../pipelines/tasks/tv2v/Task_425/README.md) | Main | 1,600 |
| `tv2v:Task_434` | [Dual IR satellite to radar video translation](../pipelines/tasks/tv2v/Task_434/README.md) | Transfer | 10,437 |
| `tv2v:Task_464` | [Air writing transcription](../pipelines/tasks/tv2v/Task_464/README.md) | Transfer | 3,116 |
| `tv2v:Task_465` | [JUMP Cell Painting organelle channel completion](../pipelines/tasks/tv2v/Task_465/README.md) | Transfer | 957,183 |
| `tv2v:Task_475` | [Front RGB to automotive radar return power](../pipelines/tasks/tv2v/Task_475/README.md) | Transfer | 10,000 |
| `tv2v:Task_477` | [GOES IR to lightning flash extent density](../pipelines/tasks/tv2v/Task_477/README.md) | Transfer | 10,000 |
| `tv2v:Task_493` | [HMI vector magnetic field to AIA 171 EUV translation](../pipelines/tasks/tv2v/Task_493/README.md) | Main | 4,344 |
| `tv2v:Task_499` | [HyperKvasir endoscopy finding timeline editing](../pipelines/tasks/tv2v/Task_499/README.md) | Transfer | 1,119 |
| `tv2v:Task_586` | [How2Sign ASL sentence prefix reconstruction](../pipelines/tasks/tv2v/Task_586/README.md) | Transfer | 27,614 |
| `tv2v:Task_612` | [MRI to radiotherapy CT synthesis](../pipelines/tasks/tv2v/Task_612/README.md) | Transfer | 2,594 |
| `tv2v:Task_614` | [Human motion to ground reaction force visualization](../pipelines/tasks/tv2v/Task_614/README.md) | Transfer | 3,600 |
| `tv2v:Task_627` | [Eye in hand RGB to bilateral tactile video translation](../pipelines/tasks/tv2v/Task_627/README.md) | Transfer | 4,213 |
| `tv2v:Task_628` | [AV2 3D cuboid annotation](../pipelines/tasks/tv2v/Task_628/README.md) | Transfer | 41,810 |
| `tv2v:Task_744` | [Echocardiography sparse expert wall annotation visualization](../pipelines/tasks/tv2v/Task_744/README.md) | Transfer | 1,625 |
| `tv2v:Task_89` | [Piano performance to score](../pipelines/tasks/tv2v/Task_89/README.md) | Transfer | 2,412 |
