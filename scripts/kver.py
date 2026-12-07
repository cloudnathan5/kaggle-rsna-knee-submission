"""Print the current version number (and docker image) of Kaggle kernels. usage: uvx --from kaggle python scripts/kver.py ohioboy/<slug> ..."""
import sys
from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
with KaggleClient() as c:
    for ref in sys.argv[1:]:
        o, s = ref.split("/"); r = ApiGetKernelRequest(); r.user_name = o; r.kernel_slug = s
        k = c.kernels.kernels_api_client.get_kernel(r)
        print(ref, k.metadata.current_version_number, (k.metadata.docker_image or "")[-20:])
