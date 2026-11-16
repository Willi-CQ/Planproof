"""Selective reuse of the existing Nemotron boundary for door inventories only."""
import io
import os
import time

from PIL import Image

from scene_refinement import Inspection
from scene_budget import usage_upper_bound


class SelectiveInspector:
    def __init__(self, request, compiler, page, specialist_factory):
        self.request, self.compiler, self.page = request, compiler, page
        self.specialist_factory = specialist_factory
        self.calls = 0

    def __call__(self, category, png, tile):
        # Other categories need a different localized inventory contract; use
        # the generic schema rather than misapplying the legacy door schema.
        tariff = self.compiler.pricing.get('nemotron')
        if category != 'door' or not self.request.allow_nemotron or not tariff:
            return self.compiler.inspect(category,png,tile)
        from planproof_feedback.images import encode_image
        if not tariff.get('model') or not tariff.get('source_url') or not tariff.get('observed_at'):
            raise ValueError('Reviewed Nemotron tariff receipt required')
        remaining=getattr(self.compiler,'deadline',time.monotonic()+30)-time.monotonic()
        if remaining<1:
            raise TimeoutError('Question deadline reached')
        service=self.specialist_factory()
        actual=service.service.backends['feedback'].settings.get('model')
        if actual!=tariff['model']:
            raise ValueError('Nemotron tariff does not match the configured provider model')
        token=self.compiler.ledger.admit(float(tariff['max_call_eur']),'nemotron:' + tariff['model'],os.getenv('PLANPROOF_SCENE_SPEND_PHASE','development'))
        charge={'provider':'nemotron','model':tariff['model'],'eur_upper_bound':float(tariff['max_call_eur']),'state':'reserved'}
        if hasattr(self.compiler,'charges'):
            self.compiler.charges.append(charge)
        image = Image.open(io.BytesIO(png)).convert('RGB')
        encoded = encode_image(image,'scene-tile-' + str(tile),self.page.source_sha256,self.page.page_index,{'max_edge':1536})
        self.calls += 1
        # Reservation remains charged: this service does not expose monetary
        # usage suitable for a defensible actual-cost settlement.
        response = service.inspect('COUNT_UNIT=door_opening. Inventory every physical door opening in this entire tile.',[encoded],timeout_seconds=min(30,remaining))
        price=usage_upper_bound(response.get('completion',{}).get('usage',{}),tariff)
        if price is not None:
            self.compiler.ledger.settle(token,price)
            charge.update(eur_upper_bound=price,state='usage_estimate')
        if response.get('status') != 'ok':
            raise ValueError('Specialist request failed')
        observed = response['result']
        if observed.get('status') != 'observed':
            raise ValueError('Specialist did not establish an inventory')
        rows = observed.get('objects',[])
        # The host's specialist normalizes returned boxes back to sent-image
        # pixel coordinates; convert those to the shared refinement contract.
        w,h = encoded.metadata['sent_size']
        objects = []
        for row in rows:
            objects.append({'bbox':[v*1000/(w if i%2==0 else h) for i,v in enumerate(row['bbox'])],
                            'status':row['status'],'reason':row['reason']})
        return Inspection.model_validate({'objects':objects,'searched_entire_tile':observed.get('scope_complete',False),
                                          'uncertainty':'' if observed.get('scope_complete') else 'Specialist search incomplete'}).model_dump()
